#!/usr/bin/env bash
# Builds the native optimised `build/cosmo_rattle_run` CLI binary using `rustc`
# (no Rust knowledge required; runs any `configs/*.yaml` file directly).

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STAGE="/tmp/cosmo_rattle_cli_build_$$"
trap 'rm -rf "$STAGE"' EXIT

mkdir -p "$STAGE/src" "$ROOT/build"

python3 - "$ROOT" "$STAGE" <<'EOF'
import pathlib, shutil, sys
src, dst = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
def strip_rattle(text: str) -> str:
    out = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith(("#![targets(", "#![dialect(")) or s == "#[total]":
            continue
        if s.startswith(("requires {", "ensures ", "ensures{")):
            continue
        out.append(line)
    return "\n".join(out) + "\n"
for name in ["lib.rt", "prng.rt", "accept.rt"]:
    (dst / "src" / name.replace(".rt", ".rs")).write_text(strip_rattle((src / "src" / name).read_text()))
for name in ["config.rs", "distributions.rs", "linalg.rs", "diagnostics.rs", "likelihood.rs", "mcmc.rs"]:
    shutil.copy(src / "src" / name, dst / "src" / name)
(dst / "main.rs").write_text(strip_rattle((src / "examples/cli/src/main.rt").read_text()))
EOF

rustc --edition 2024 --crate-type lib --crate-name cosmo_rattle -O \
    "$STAGE/src/lib.rs" -o "$STAGE/libcosmo_rattle.rlib"
rustc --edition 2024 -O --extern cosmo_rattle="$STAGE/libcosmo_rattle.rlib" \
    "$STAGE/main.rs" -o "$ROOT/build/cosmo_rattle_run"

echo "Built: $ROOT/build/cosmo_rattle_run"
echo "Run:   $ROOT/build/cosmo_rattle_run configs/flat_lcdm.yaml"
