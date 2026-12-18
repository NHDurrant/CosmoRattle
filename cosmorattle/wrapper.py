"""Zero-overhead Python wrapper around the compiled CosmoRattle CLI binary.

All MCMC sampling, PRNG, Cholesky adaptation, and diagnostics execute in the
compiled `build/cosmo_rattle_run` executable — Python is used strictly for
configuration, launching, and loading results into NumPy / GetDist.
"""

from __future__ import annotations

import os
import pathlib
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Union

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT_BINARY = REPO_ROOT / "build" / "cosmo_rattle_run"
BUILD_SCRIPT = REPO_ROOT / "scripts" / "build_native_cli.sh"
DEFAULT_WORKER = REPO_ROOT / "python_ref" / "cobaya_worker.py"


@dataclass
class ParamSummary:
    name: str
    mean: float
    std: float
    split_rhat: float
    r_minus_1: float
    ess: float


@dataclass
class RunResult:
    """Structured output of a compiled CosmoRattle run."""

    name: str
    output_root: Optional[pathlib.Path]
    n_chains: int
    n_steps: int
    burn_in: int
    thin: int
    elapsed_ms: float
    steps_per_sec: float
    acceptance_rate: float
    summaries: Dict[str, ParamSummary]
    stdout: str

    @property
    def param_names(self) -> List[str]:
        return list(self.summaries.keys())

    @property
    def means(self) -> Dict[str, float]:
        return {k: v.mean for k, v in self.summaries.items()}

    @property
    def stds(self) -> Dict[str, float]:
        return {k: v.std for k, v in self.summaries.items()}

    @property
    def max_rhat(self) -> float:
        return max(v.split_rhat for v in self.summaries.values())

    @property
    def max_r_minus_1(self) -> float:
        return max(v.r_minus_1 for v in self.summaries.values())

    @property
    def min_ess(self) -> float:
        return min(v.ess for v in self.summaries.values())

    def load_chains(self) -> List[np.ndarray]:
        """Loads raw per-chain arrays of shape `(n_samples, d)` from `<output_root>_i.txt`."""
        if self.output_root is None:
            raise ValueError("No output_root was set for this run; cannot load chains.")
        chains: List[np.ndarray] = []
        for idx in range(1, self.n_chains + 1):
            fp = pathlib.Path(f"{self.output_root}_{idx}.txt")
            arr = np.loadtxt(fp, dtype=np.float64)
            if arr.ndim == 1:
                arr = arr[None, :]
            # Columns: [weight, minuslogpost, p_0, p_1, ...]
            chains.append(arr[:, 2:])
        return chains

    def load_samples(self) -> np.ndarray:
        """Returns pooled post-burn-in samples of shape `(total_samples, d)`."""
        return np.vstack(self.load_chains())

    def to_getdist(self, ignore_rows: float = 0.0):
        """Loads the exported chains directly into `getdist.MCSamples`."""
        if self.output_root is None:
            raise ValueError("No output_root was set for this run; cannot load GetDist samples.")
        from getdist import loadMCSamples

        return loadMCSamples(str(self.output_root), settings={"ignore_rows": ignore_rows})

    def summary_table(self) -> str:
        lines = [
            f"CosmoRattle run '{self.name}' "
            f"({self.n_chains}x{self.n_steps} steps in {self.elapsed_ms:.2f} ms, "
            f"{self.steps_per_sec:,.0f} steps/s, acc={self.acceptance_rate:.3f})",
            f"{'Parameter':<14} {'Mean':>12} {'Std':>12} {'split_Rhat':>10} {'R-1':>10} {'ESS':>10}",
        ]
        for s in self.summaries.values():
            lines.append(
                f"{s.name:<14} {s.mean:>12.5f} {s.std:>12.5f} "
                f"{s.split_rhat:>10.4f} {s.r_minus_1:>10.5f} {s.ess:>10.1f}"
            )
        return "\n".join(lines)


def ensure_binary(
    binary_path: Optional[Union[str, pathlib.Path]] = None,
    rebuild: bool = False,
) -> pathlib.Path:
    """Returns path to the compiled `cosmo_rattle_run` binary, building it once if missing."""
    target = pathlib.Path(binary_path) if binary_path is not None else DEFAULT_BINARY
    if rebuild or not target.exists():
        if binary_path is not None and target != DEFAULT_BINARY:
            raise FileNotFoundError(f"CosmoRattle binary not found at '{target}'")
        if not BUILD_SCRIPT.exists():
            raise FileNotFoundError(f"Build script not found at '{BUILD_SCRIPT}'")
        proc = subprocess.run(
            ["bash", str(BUILD_SCRIPT)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Failed to build CosmoRattle native CLI:\n{proc.stdout}\n{proc.stderr}"
            )
    return target


def compile_shared_likelihood(
    source_path: Union[str, pathlib.Path],
    output_so: Union[str, pathlib.Path],
    compiler: str = "auto",
    extra_flags: Sequence[str] = (),
) -> pathlib.Path:
    """Compiles a C (`.c`), C++ (`.cpp`/`.cc`), or Fortran (`.f90`/`.f95`) likelihood into a `.so`.

    The resulting shared library plugs directly into `likelihood={"type": "shared_library", "path": ...}`
    with ~3 ns FFI call overhead.
    """
    src = pathlib.Path(source_path).resolve()
    out = pathlib.Path(output_so).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    ext = src.suffix.lower()

    if compiler == "auto":
        if ext == ".c":
            cmd = ["cc", "-O3", "-march=native", "-std=c99", "-shared", "-fPIC"]
        elif ext in (".cpp", ".cc", ".cxx"):
            cmd = ["c++", "-O3", "-march=native", "-std=c++17", "-shared", "-fPIC"]
        elif ext in (".f90", ".f95", ".f03", ".f08", ".f"):
            cmd = ["gfortran", "-O3", "-march=native", "-shared", "-fPIC"]
        else:
            raise ValueError(f"Unsupported source extension '{ext}'; specify compiler explicitly.")
    else:
        cmd = [compiler, "-O3", "-shared", "-fPIC"]

    cmd.extend(extra_flags)
    cmd.extend([str(src), "-lm", "-o", str(out)])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Compilation failed ({' '.join(cmd)}):\n{proc.stderr}")
    return out


def _fmt_yaml_val(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if v is None:
        return "none"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return repr(float(v))
    if isinstance(v, str):
        escaped = v.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    if isinstance(v, np.ndarray):
        v = v.tolist()
    if isinstance(v, (list, tuple)):
        if v and isinstance(v[0], (list, tuple, np.ndarray)):
            rows = ",\n    ".join(_fmt_yaml_val(r) for r in v)
            return f"[\n    {rows}\n  ]"
        return "[" + ", ".join(_fmt_yaml_val(x) for x in v) + "]"
    raise TypeError(f"Unsupported YAML value type: {type(v).__name__}")


def format_yaml_config(
    params: Mapping[str, Mapping[str, Any]],
    likelihood: Mapping[str, Any],
    sampler: Optional[Mapping[str, Any]] = None,
    name: str = "cosmorattle_py_run",
    output_root: Optional[Union[str, pathlib.Path]] = None,
    parallel: bool = True,
) -> str:
    """Serialises Python dicts into a clean CosmoRattle YAML configuration string."""
    lines = ["run:"]
    lines.append(f"  name: {_fmt_yaml_val(name)}")
    if output_root is not None:
        lines.append(f"  output_root: {_fmt_yaml_val(str(output_root))}")
    lines.append(f"  parallel: {_fmt_yaml_val(parallel)}")

    lines.append("\nsampler:")
    samp = dict(sampler or {})
    samp.setdefault("n_chains", 4)
    samp.setdefault("n_steps", 20_000)
    samp.setdefault("burn_in", 4_000)
    for k, v in samp.items():
        lines.append(f"  {k}: {_fmt_yaml_val(v)}")

    lines.append("\nparams:")
    for pname, pcfg in params.items():
        lines.append(f"  {pname}:")
        for k, v in pcfg.items():
            lines.append(f"    {k}: {_fmt_yaml_val(v)}")

    lines.append("\nlikelihood:")
    for k, v in likelihood.items():
        lines.append(f"  {k}: {_fmt_yaml_val(v)}")

    return "\n".join(lines) + "\n"


def _parse_cli_output(
    stdout: str,
    output_root: Optional[pathlib.Path],
) -> RunResult:
    name_m = re.search(r"=== CosmoRattle:\s*(.+?)\s*===", stdout)
    name = name_m.group(1) if name_m else "cosmorattle_run"

    meta_m = re.search(
        r"(\d+)\s+chains\s+x\s+(\d+)\s+steps\s+\(burn_in=(\d+),\s+thin=(\d+).*?\)\s+in\s+([0-9.]+)\s+ms\s+\(([0-9.]+)\s+steps/s\)",
        stdout,
    )
    if not meta_m:
        raise RuntimeError(f"Could not parse CosmoRattle CLI output:\n{stdout}")
    n_chains = int(meta_m.group(1))
    n_steps = int(meta_m.group(2))
    burn_in = int(meta_m.group(3))
    thin = int(meta_m.group(4))
    elapsed_ms = float(meta_m.group(5))
    steps_per_sec = float(meta_m.group(6))

    acc_m = re.search(r"mean acceptance\s*=\s*([0-9.]+)", stdout)
    acc = float(acc_m.group(1)) if acc_m else float("nan")

    summaries: Dict[str, ParamSummary] = {}
    row_re = re.compile(
        r"^\s+([A-Za-z_][A-Za-z0-9_]*)\s+([-+]?[0-9.]+(?:e[-+]?\d+)?)\s+"
        r"([0-9.]+(?:e[-+]?\d+)?)\s+([0-9.]+|nan|inf)\s+([0-9.]+|nan|inf)\s+([0-9.]+|nan|inf)\s*$"
    )
    in_table = False
    for line in stdout.splitlines():
        if "Parameter" in line and "split_Rhat" in line:
            in_table = True
            continue
        if in_table:
            if not line.strip():
                break
            m = row_re.match(line)
            if m:
                ps = ParamSummary(
                    name=m.group(1),
                    mean=float(m.group(2)),
                    std=float(m.group(3)),
                    split_rhat=float(m.group(4)),
                    r_minus_1=float(m.group(5)),
                    ess=float(m.group(6)),
                )
                summaries[ps.name] = ps

    if output_root is None:
        out_m = re.search(r"Saved GetDist chains & summary to:\s+(.+?)_\*\.txt", stdout)
        if out_m:
            output_root = pathlib.Path(out_m.group(1))

    return RunResult(
        name=name,
        output_root=output_root,
        n_chains=n_chains,
        n_steps=n_steps,
        burn_in=burn_in,
        thin=thin,
        elapsed_ms=elapsed_ms,
        steps_per_sec=steps_per_sec,
        acceptance_rate=acc,
        summaries=summaries,
        stdout=stdout,
    )


def run_yaml(
    yaml_path: Union[str, pathlib.Path],
    binary_path: Optional[Union[str, pathlib.Path]] = None,
    cwd: Optional[Union[str, pathlib.Path]] = None,
    verbose: bool = False,
) -> RunResult:
    """Executes the compiled CosmoRattle binary on an existing `.yaml` config file."""
    exe = ensure_binary(binary_path)
    cfg_path = pathlib.Path(yaml_path).resolve()
    run_cwd = str(pathlib.Path(cwd).resolve()) if cwd is not None else str(REPO_ROOT)

    proc = subprocess.run(
        [str(exe), str(cfg_path)],
        cwd=run_cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    if verbose and proc.stdout:
        print(proc.stdout, end="")
    if proc.returncode != 0:
        raise RuntimeError(
            f"CosmoRattle exited with code {proc.returncode}:\n{proc.stderr}\n{proc.stdout}"
        )

    res = _parse_cli_output(proc.stdout, None)
    if res.output_root is not None and not res.output_root.is_absolute():
        res.output_root = pathlib.Path(run_cwd) / res.output_root
    return res


def run(
    params: Mapping[str, Mapping[str, Any]],
    likelihood: Mapping[str, Any],
    sampler: Optional[Mapping[str, Any]] = None,
    name: str = "cosmorattle_py_run",
    output_root: Optional[Union[str, pathlib.Path]] = None,
    parallel: bool = True,
    binary_path: Optional[Union[str, pathlib.Path]] = None,
    verbose: bool = False,
) -> RunResult:
    """Configures and runs a compiled CosmoRattle MCMC analysis directly from Python dicts.

    Zero performance loss: writes a temporary YAML config once (< 0.5 ms) and runs the
    entire MCMC inside the compiled `cosmo_rattle_run` binary.
    """
    resolved_out = (
        pathlib.Path(output_root).resolve()
        if output_root is not None
        else pathlib.Path(tempfile.mkdtemp(prefix="cosmorattle_out_")) / name
    )
    yaml_text = format_yaml_config(
        params=params,
        likelihood=likelihood,
        sampler=sampler,
        name=name,
        output_root=resolved_out,
        parallel=parallel,
    )
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as tf:
        tf.write(yaml_text)
        tmp_yaml = pathlib.Path(tf.name)

    try:
        return run_yaml(tmp_yaml, binary_path=binary_path, verbose=verbose)
    finally:
        try:
            tmp_yaml.unlink()
        except OSError:
            pass


def run_cobaya(
    cobaya_yaml: Optional[Union[str, pathlib.Path]] = None,
    cobaya_info: Optional[Mapping[str, Any]] = None,
    params: Optional[Mapping[str, Mapping[str, Any]]] = None,
    sampler: Optional[Mapping[str, Any]] = None,
    name: str = "cosmorattle_cobaya",
    output_root: Optional[Union[str, pathlib.Path]] = None,
    parallel: bool = True,
    python_bin: Optional[str] = None,
    include_cobaya_prior: bool = False,
    omp_threads: Optional[int] = None,
    binary_path: Optional[Union[str, pathlib.Path]] = None,
    verbose: bool = False,
) -> RunResult:
    """Runs any Cobaya YAML or Cobaya info dict (including CAMB/Planck) via CosmoRattle's
    parallel persistent binary-framed workers (`type: cobaya_bridge`).

    Automatically sets `python_bin = sys.executable` and `omp_threads = max(1, cores // n_chains)`
    unless overridden.
    """
    if (cobaya_yaml is None) == (cobaya_info is None):
        raise ValueError("Specify exactly one of `cobaya_yaml` or `cobaya_info`.")

    tmp_cobaya_yaml: Optional[pathlib.Path] = None
    if cobaya_info is not None:
        import yaml  # type: ignore

        with tempfile.NamedTemporaryFile("w", suffix="_cobaya.yaml", delete=False) as tf:
            yaml.safe_dump(dict(cobaya_info), tf, sort_keys=False)
            tmp_cobaya_yaml = pathlib.Path(tf.name)
        yaml_target = tmp_cobaya_yaml
        source_params = cobaya_info.get("params", {})
    else:
        yaml_target = pathlib.Path(cobaya_yaml).resolve()  # type: ignore[arg-type]
        source_params = {}
        if params is None:
            import yaml  # type: ignore

            loaded = yaml.safe_load(yaml_target.read_text())
            source_params = loaded.get("params", {})

    # Auto-derive CosmoRattle `params:` from Cobaya `params:` if user did not override.
    if params is None:
        derived_params: Dict[str, Dict[str, Any]] = {}
        for pname, pspec in source_params.items():
            if not isinstance(pspec, Mapping) or "prior" not in pspec:
                continue
            pr = pspec["prior"]
            if isinstance(pr, Mapping) and "min" in pr and "max" in pr:
                lo, hi = float(pr["min"]), float(pr["max"])
            elif isinstance(pr, (list, tuple)) and len(pr) == 2:
                lo, hi = float(pr[0]), float(pr[1])
            else:
                raise ValueError(f"Unsupported prior format for '{pname}': {pr}")
            entry: Dict[str, Any] = {"prior": [lo, hi]}
            if "latex" in pspec:
                entry["latex"] = str(pspec["latex"])
            if "proposal" in pspec:
                entry["proposal"] = float(pspec["proposal"])
            if "ref" in pspec and isinstance(pspec["ref"], Mapping):
                ref = pspec["ref"]
                if "loc" in ref and "scale" in ref:
                    entry["ref"] = [float(ref["loc"]), float(ref["scale"])]
            derived_params[pname] = entry
        params = derived_params

    samp = dict(sampler or {})
    n_chains = int(samp.get("n_chains", 4))
    if omp_threads is None:
        cores = os.cpu_count() or 4
        omp_threads = max(1, cores // max(1, n_chains))

    likelihood = {
        "type": "cobaya_bridge",
        "python_bin": python_bin or sys.executable,
        "worker_script": str(DEFAULT_WORKER),
        "cobaya_yaml": str(yaml_target),
        "include_cobaya_prior": include_cobaya_prior,
        "omp_threads": int(omp_threads),
    }

    try:
        return run(
            params=params,
            likelihood=likelihood,
            sampler=samp,
            name=name,
            output_root=output_root,
            parallel=parallel,
            binary_path=binary_path,
            verbose=verbose,
        )
    finally:
        if tmp_cobaya_yaml is not None:
            try:
                tmp_cobaya_yaml.unlink()
            except OSError:
                pass
