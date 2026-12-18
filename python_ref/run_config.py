#!/usr/bin/env python3
"""Zero-Rust Python CLI runner for CosmoRattle YAML configs.

Runs the exact same `.yaml` configuration files as the compiled `cosmo_rattle_run`
binary and exports GetDist/Cobaya-compatible `<output_root>_1.txt`, `.paramnames`,
and `.summary.txt`.

Usage:
  python3 python_ref/run_config.py configs/flat_lcdm.yaml
"""

from __future__ import annotations

import pathlib
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from cosmo_rattle_ref import (
    FlatLcdmToy,
    McmcConfig,
    MultivariateGaussian,
    NormalSampler,
    flat_lcdm_distance_modulus,
    flat_lcdm_ez,
    run_multi_chain,
)


def _load_yaml(path: pathlib.Path) -> Dict[str, Any]:
    text = path.read_text()
    try:
        import yaml  # type: ignore

        return yaml.safe_load(text)
    except ImportError:
        # Minimal fallback parser for the CosmoRattle YAML subset when PyYAML is absent.
        import ast

        def strip_comment(line: str) -> str:
            in_s = in_d = False
            i = 0
            while i < len(line):
                c = line[i]
                if c == "\\" and (in_s or in_d):
                    i += 2
                    continue
                if c == "'" and not in_d:
                    in_s = not in_s
                elif c == '"' and not in_s:
                    in_d = not in_d
                elif c == "#" and not in_s and not in_d:
                    return line[:i]
                i += 1
            return line

        def parse_scalar(val: str) -> Any:
            s = val.strip()
            low = s.lower()
            if low in ("true", "yes", "on"):
                return True
            if low in ("false", "no", "off"):
                return False
            if low in ("none", "null", ""):
                return None
            if (s.startswith("[") and s.endswith("]")) or (s.startswith('"') and s.endswith('"')) or (s.startswith("'") and s.endswith("'")):
                return ast.literal_eval(s)
            try:
                return int(s.replace("_", ""))
            except ValueError:
                pass
            try:
                return float(s.replace("_", ""))
            except ValueError:
                return s

        logical: List[Tuple[int, str]] = []
        acc, acc_indent, depth = "", 0, 0
        for raw in text.splitlines():
            clean = strip_comment(raw).rstrip()
            if not clean.strip():
                continue
            indent = len(clean) - len(clean.lstrip(" "))
            if depth > 0:
                acc += " " + clean.strip()
            else:
                acc = clean.strip()
                acc_indent = indent
            depth += clean.count("[") - clean.count("]")
            if depth == 0:
                logical.append((acc_indent, acc))

        data: Dict[str, Any] = {}
        sec = ""
        cur_param = ""
        param_indent = None
        for indent, content in logical:
            k, v = content.split(":", 1)
            k, v = k.strip(), v.strip()
            if indent == 0:
                sec = k
                data[sec] = {}
                cur_param = ""
                param_indent = None
            elif sec == "params":
                if param_indent is None or indent <= param_indent:
                    param_indent = indent
                    cur_param = k
                    data[sec][cur_param] = {}
                else:
                    data[sec][cur_param][k] = parse_scalar(v)
            else:
                data[sec][k] = parse_scalar(v)
        return data


def _resolve_initials(
    params: List[Tuple[str, Dict[str, Any]]],
    n_chains: int,
    seed: int,
    explicit: Any,
) -> List[List[float]]:
    if explicit is not None:
        return [[float(x) for x in row] for row in explicit]
    sampler = NormalSampler.for_chain(seed ^ 0x517C_C1B7_2722_0A95, 0)
    inits: List[List[float]] = []
    for _ in range(n_chains):
        pt: List[float] = []
        for _, p in params:
            lo, hi = float(p["prior"][0]), float(p["prior"][1])
            ref = p.get("ref", [0.5 * (lo + hi), 0.1 * (hi - lo)])
            draw = float(ref[0]) + float(ref[1]) * sampler.next_standard_normal()
            margin = 1e-6 * (hi - lo)
            pt.append(max(lo + margin, min(hi - margin, draw)))
        inits.append(pt)
    return inits


def run_yaml_file(path: pathlib.Path) -> None:
    raw = _load_yaml(path)
    run_sec = raw.get("run", {})
    samp_sec = raw.get("sampler", {})
    params_sec = raw.get("params", {})
    like_sec = raw.get("likelihood", {})

    run_name = str(run_sec.get("name", path.stem))
    output_root = run_sec.get("output_root")
    n_chains = int(samp_sec.get("n_chains", 4))
    cfg = McmcConfig(
        n_steps=int(samp_sec.get("n_steps", 20_000)),
        burn_in=int(samp_sec.get("burn_in", 4_000)),
        thin=int(samp_sec.get("thin", 1)),
        adapt_start=int(samp_sec.get("adapt_start", 200)),
        adapt_interval=int(samp_sec.get("adapt_interval", 50)),
        adapt_jitter=float(samp_sec.get("adapt_jitter", 1e-8)),
        tune_scale=bool(samp_sec.get("tune_scale", True)),
        scale_sq_override=samp_sec.get("scale_sq_override"),
        seed=int(samp_sec.get("seed", 42)),
    )

    params = list(params_sec.items())
    lowers = [float(p["prior"][0]) for _, p in params]
    uppers = [float(p["prior"][1]) for _, p in params]
    proposals = []
    for _, p in params:
        if "proposal" in p:
            proposals.append(float(p["proposal"]))
        else:
            lo, hi = float(p["prior"][0]), float(p["prior"][1])
            proposals.append(0.05 * (hi - lo))

    g_priors = []
    for idx, (_, p) in enumerate(params):
        if "gaussian_prior" in p and p["gaussian_prior"] is not None:
            mu, sd = float(p["gaussian_prior"][0]), float(p["gaussian_prior"][1])
            g_priors.append((idx, mu, 1.0 / sd))

    kind = str(like_sec["type"])
    if kind == "multivariate_gaussian":
        mean = [float(x) for x in like_sec["mean"]]
        if "cov" in like_sec:
            cov = np.asarray(like_sec["cov"], dtype=np.float64)
        else:
            stds = np.asarray(like_sec["std"], dtype=np.float64)
            corr = np.asarray(like_sec["corr"], dtype=np.float64)
            cov = corr * np.outer(stds, stds)
        base = MultivariateGaussian(mean, cov)

        def log_post(theta: np.ndarray) -> float:
            for i in range(len(lowers)):
                if not (lowers[i] <= theta[i] <= uppers[i]):
                    return -float("inf")
            lp = base.log_posterior(theta)
            for idx, mu, inv_s in g_priors:
                z = (theta[idx] - mu) * inv_s
                lp -= 0.5 * z * z
            return lp

    elif kind == "flat_lcdm":
        z_mu = [float(x) for x in like_sec.get("z_mu", [])]
        mu_obs = [float(x) for x in like_sec.get("mu_obs", [])]
        mu_err = [float(x) for x in like_sec.get("mu_err", [])]
        z_hz = [float(x) for x in like_sec.get("z_hz", [])]
        hz_obs = [float(x) for x in like_sec.get("hz_obs", [])]
        hz_err = [float(x) for x in like_sec.get("hz_err", [])]
        if "synthetic_truth" in like_sec:
            h0_t, om_t = float(like_sec["synthetic_truth"][0]), float(like_sec["synthetic_truth"][1])
            if not mu_obs and z_mu:
                mu_obs = [flat_lcdm_distance_modulus(z, h0_t, om_t) for z in z_mu]
            if not hz_obs and z_hz:
                hz_obs = [h0_t * flat_lcdm_ez(z, om_t) for z in z_hz]
        base = FlatLcdmToy(
            z_mu,
            mu_obs,
            mu_err,
            z_hz,
            hz_obs,
            hz_err,
            lower=(lowers[0], lowers[1]),
            upper=(uppers[0], uppers[1]),
        )

        def log_post(theta: np.ndarray) -> float:
            lp = base.log_posterior(theta)
            if not np.isfinite(lp):
                return -float("inf")
            for idx, mu, inv_s in g_priors:
                z = (theta[idx] - mu) * inv_s
                lp -= 0.5 * z * z
            return lp

    else:
        raise ValueError(f"Unsupported likelihood.type: {kind}")

    initials = _resolve_initials(params, n_chains, cfg.seed, samp_sec.get("initials"))
    t0 = time.perf_counter()
    chains, summaries = run_multi_chain(log_post, initials, proposals, cfg)
    elapsed_ms = (time.perf_counter() - t0) * 1e3
    mean_acc = float(np.mean([c.acceptance_rate for c in chains]))
    max_rhat = max(s["rhat"] for s in summaries)
    max_rm1 = max(s["r_minus_1"] for s in summaries)
    min_ess = min(s["ess"] for s in summaries)

    print(f"=== CosmoRattle (Python runner): {run_name} ===")
    print(
        f"  {n_chains} chains x {cfg.n_steps} steps (burn_in={cfg.burn_in}, thin={cfg.thin}) "
        f"in {elapsed_ms:.1f} ms ({(n_chains * cfg.n_steps) / (elapsed_ms * 1e-3):.0f} steps/s)"
    )
    print(
        f"  mean acceptance = {mean_acc:.3f} | max split R-hat = {max_rhat:.4f} | "
        f"max R-1 = {max_rm1:.5f} | min ESS = {min_ess:.1f}\n"
    )
    print(f"  {'Parameter':<14} {'Mean':>12} {'Std':>12} {'split_Rhat':>10} {'R-1':>10} {'ESS':>10}")
    for (pname, _), s in zip(params, summaries):
        print(
            f"  {pname:<14} {s['mean']:>12.5f} {s['std']:>12.5f} "
            f"{s['rhat']:>10.4f} {s['r_minus_1']:>10.5f} {s['ess']:>10.1f}"
        )

    if output_root:
        root_path = pathlib.Path(str(output_root))
        root_path.parent.mkdir(parents=True, exist_ok=True)
        pn_lines = [f"{pname}\t{p.get('latex', pname)}\n" for pname, p in params]
        pathlib.Path(f"{output_root}.paramnames").write_text("".join(pn_lines))
        for idx, ch in enumerate(chains):
            lines = []
            for row, lp in zip(ch.samples, ch.log_posteriors):
                vals = " ".join(f"{v:.12e}" for v in row)
                lines.append(f"1.0 {-lp:.12e} {vals}\n")
            pathlib.Path(f"{output_root}_{idx + 1}.txt").write_text("".join(lines))
        print(f"\n  Saved GetDist chains to: {output_root}_*.txt, {output_root}.paramnames")


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] in ("-h", "--help"):
        print("Usage: python3 python_ref/run_config.py <config.yaml>")
        sys.exit(0 if len(sys.argv) == 2 else 2)
    run_yaml_file(pathlib.Path(sys.argv[1]))


if __name__ == "__main__":
    main()
