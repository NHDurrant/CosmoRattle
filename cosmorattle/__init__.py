"""CosmoRattle Python wrapper — zero-overhead interface to the compiled binary.

Configure and launch cosmological MCMC runs from Python scripts or notebooks
while executing the entire sampler inside the compiled native `cosmo_rattle_run`
binary (5–18 million steps/s for native/C/C++/Fortran likelihoods; parallel
GIL-free workers for Cobaya + CAMB).
"""

from .wrapper import (
    ParamSummary,
    RunResult,
    compile_shared_likelihood,
    ensure_binary,
    format_yaml_config,
    run,
    run_cobaya,
    run_yaml,
)

__all__ = [
    "ParamSummary",
    "RunResult",
    "compile_shared_likelihood",
    "ensure_binary",
    "format_yaml_config",
    "run",
    "run_cobaya",
    "run_yaml",
]
