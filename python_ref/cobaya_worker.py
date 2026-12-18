#!/usr/bin/env python3
"""Persistent binary-framed Cobaya + CAMB worker for CosmoRattle.

Protocol over raw stdin / stdout pipes (little-endian IEEE-754 binary64):
  1. Startup: redirects Python stdout -> stderr so Cobaya/CAMB logs never corrupt
     the binary channel; loads `cobaya.model.get_model(cobaya_yaml)`; verifies
     parameter mapping; writes 1-byte magic `b'C'` on raw stdout (or `b'E'` +
     uint32 length + UTF-8 error message on failure).
  2. Loop:
     - `b'E'` + `d * 8` bytes (`<d` doubles) -> evaluates Cobaya `loglike` or
       `logpost` -> writes `8` bytes (`<d` double).
     - `b'Q'` or EOF -> exits cleanly.

Spawning one worker per chain bypasses the Python GIL completely while adding
only ~10 microseconds of pipe overhead per evaluation.
"""

from __future__ import annotations

import argparse
import math
import os
import pathlib
import struct
import sys


def _send_error(raw_out, msg: str) -> None:
    encoded = msg.encode("utf-8", errors="replace")[:4000]
    raw_out.write(b"E" + struct.pack("<I", len(encoded)) + encoded)
    raw_out.flush()


def _read_exact(raw_in, n: int) -> bytes:
    chunks = []
    remaining = n
    while remaining > 0:
        chunk = raw_in.read(remaining)
        if not chunk:
            return b""
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def main() -> None:
    # Reserve fd 1 strictly for the binary protocol; route all print/logging to stderr.
    raw_out = os.fdopen(os.dup(1), "wb", buffering=0)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    raw_in = sys.stdin.buffer

    parser = argparse.ArgumentParser()
    parser.add_argument("--cobaya-yaml", required=True)
    parser.add_argument("--params", required=True, help="Comma-separated CosmoRattle parameter names")
    parser.add_argument("--mode", choices=["loglike", "logpost"], default="loglike")
    args = parser.parse_args()

    try:
        import logging
        from cobaya.log import LoggedError, logger_setup
        from cobaya.model import get_model
        from cobaya.yaml import yaml_load_file

        yaml_path = pathlib.Path(args.cobaya_yaml).resolve()
        # Allow external Python likelihood modules living alongside the YAML file to import cleanly.
        yaml_dir = str(yaml_path.parent)
        if yaml_dir not in sys.path:
            sys.path.insert(0, yaml_dir)

        logger_setup(debug=False)
        logging.getLogger("cobaya").setLevel(logging.ERROR)

        info = yaml_load_file(str(yaml_path))
        model = get_model(info)

        cobaya_params = list(model.parameterization.sampled_params())
        req_params = [p.strip() for p in args.params.split(",") if p.strip()]
        if len(req_params) != len(cobaya_params):
            raise ValueError(
                f"Parameter count mismatch: CosmoRattle has {req_params}, "
                f"Cobaya YAML samples {cobaya_params}"
            )
        if set(req_params) != set(cobaya_params):
            raise ValueError(
                f"Parameter name mismatch: CosmoRattle has {req_params}, "
                f"Cobaya YAML samples {cobaya_params}"
            )

        # Permute incoming CosmoRattle vector into Cobaya's sampled_params order.
        idx_map = [req_params.index(name) for name in cobaya_params]
        identity_order = idx_map == list(range(len(idx_map)))
    except Exception as exc:
        _send_error(raw_out, f"Cobaya worker init failed: {exc}")
        sys.exit(1)

    # Handshake OK.
    raw_out.write(b"C")
    raw_out.flush()

    dim = len(req_params)
    in_fmt = struct.Struct(f"<{dim}d")
    out_fmt = struct.Struct("<d")
    n_bytes = dim * 8
    use_logpost = args.mode == "logpost"
    neg_inf_bytes = out_fmt.pack(-math.inf)

    while True:
        op = raw_in.read(1)
        if not op or op == b"Q":
            break
        if op != b"E":
            break
        payload = _read_exact(raw_in, n_bytes)
        if len(payload) != n_bytes:
            break
        theta = in_fmt.unpack(payload)
        vec = theta if identity_order else [theta[i] for i in idx_map]
        try:
            if use_logpost:
                val = float(model.logpost(vec))
            else:
                val = float(model.loglike(vec, return_derived=False))
            if not math.isfinite(val):
                raw_out.write(neg_inf_bytes)
            else:
                raw_out.write(out_fmt.pack(val))
        except Exception:
            raw_out.write(neg_inf_bytes)
        raw_out.flush()


if __name__ == "__main__":
    main()
