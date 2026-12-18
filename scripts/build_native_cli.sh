#!/usr/bin/env bash
# Builds the native optimised `build/cosmo_rattle_run` CLI binary with full FFI
# support (C/C++/Fortran shared_library + persistent Python Cobaya/CAMB workers),
# plus the example compiled C likelihood `build/libbao_like.so`.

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
for name in ["config.rs", "distributions.rs", "ffi.rs", "linalg.rs", "diagnostics.rs", "likelihood.rs", "mcmc.rs"]:
    shutil.copy(src / "src" / name, dst / "src" / name)
(dst / "main.rs").write_text(strip_rattle((src / "examples/cli/src/main.rt").read_text()))
EOF

# 1. Compile the portable C99 FFI/IPC bridge into a static archive.
cc -O3 -std=c99 -Wall -Wextra -c "$ROOT/ffi/cosmorattle_bridge.c" -o "$STAGE/cosmorattle_bridge.o"
ar rcs "$STAGE/libcosmorattle_bridge.a" "$STAGE/cosmorattle_bridge.o"

# 2. Compile the example C99 shared-library likelihood (`build/libbao_like.so`).
cc -O3 -std=c99 -shared -fPIC "$ROOT/ffi/c_example/bao_like.c" -lm -o "$ROOT/build/libbao_like.so"

# 3. Compile CosmoRattle library + CLI binary with `external_ffi` enabled.
rustc --edition 2024 --crate-type lib --crate-name cosmo_rattle_ext -O \
    --cfg 'feature="external_ffi"' \
    "$STAGE/src/lib.rs" -o "$STAGE/libcosmo_rattle_ext.rlib"

rustc --edition 2024 -O \
    --cfg 'feature="external_ffi"' \
    --extern cosmo_rattle_ext="$STAGE/libcosmo_rattle_ext.rlib" \
    -L native="$STAGE" -l static=cosmorattle_bridge -l dl -l m \
    "$STAGE/main.rs" -o "$ROOT/build/cosmo_rattle_run"

echo "Built: $ROOT/build/cosmo_rattle_run (with C/C++/Fortran FFI + Cobaya/CAMB bridge)"
echo "Built: $ROOT/build/libbao_like.so (example C99 likelihood)"
echo ""
echo "Try:"
echo "  $ROOT/build/cosmo_rattle_run configs/flat_lcdm.yaml"
echo "  $ROOT/build/cosmo_rattle_run configs/c_shared_lib.yaml"
echo "  $ROOT/build/cosmo_rattle_run configs/cobaya_camb_bao.yaml"
