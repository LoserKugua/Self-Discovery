#!/usr/bin/env python
"""Check whether Qwen3.5 / Qwen3-Next GDN layers take the fast path.

    python scripts/checks/check_fast_path.py

`transformers` implements GDN twice:
    fast : fla Triton kernels (chunk_gated_delta_rule) + causal_conv1d
    slow : torch_chunk_gated_delta_rule, a pure-PyTorch chunked loop
The gate requires all four symbols:
    is_fast_path_available = all((causal_conv1d_fn, causal_conv1d_update,
                                  chunk_gated_delta_rule, fused_recurrent_gated_delta_rule))
The slow path is the main bottleneck at 32k sequences (110 s/it measured vs 19 s/it).
"""

from __future__ import annotations

import importlib.util
import sys


def spec(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def main() -> int:
    import torch
    import transformers

    print("=== environment ===")
    print(f"  torch        {torch.__version__} (cuda {torch.version.cuda})")
    print(f"  transformers {transformers.__version__}")

    print("\n=== dependencies ===")
    fla_ok = spec("fla")
    conv_ok = spec("causal_conv1d")
    print(f"  fla           {'OK' if fla_ok else 'MISSING'}   (pip install -U fla-core)")
    print(f"  causal_conv1d {'OK' if conv_ok else 'MISSING'}   (pip install causal-conv1d)")

    if fla_ok:
        try:
            import fla

            print(f"  fla version   {getattr(fla, '__version__', 'unknown')}")
            from fla.ops.gated_delta_rule import (  # noqa: F401
                chunk_gated_delta_rule,
                fused_recurrent_gated_delta_rule,
            )

            print("  fla GDN ops   import OK")
        except Exception as exc:  # noqa: BLE001
            print(f"  fla GDN ops   import failed: {type(exc).__name__}: {exc}")
            fla_ok = False

    if conv_ok:
        try:
            from causal_conv1d import causal_conv1d_fn, causal_conv1d_update  # noqa: F401

            print("  causal_conv1d import OK")
        except Exception as exc:  # noqa: BLE001
            print(f"  causal_conv1d import failed: {type(exc).__name__}: {exc}")
            conv_ok = False

    print("\n=== Qwen3.5 GDN fast path ===")
    try:
        import transformers.models.qwen3_5.modeling_qwen3_5 as m
    except ImportError as exc:
        print(f"  cannot import modeling_qwen3_5: {exc}")
        return 1

    fast = getattr(m, "is_fast_path_available", None)
    print(f"  is_fast_path_available = {fast}")
    for name in (
        "causal_conv1d_fn",
        "causal_conv1d_update",
        "chunk_gated_delta_rule",
        "fused_recurrent_gated_delta_rule",
    ):
        value = getattr(m, name, "N/A")
        print(f"  {name:34s} = {'None' if value is None else 'set'}")

    print()
    if fast:
        print("result: using the fla Triton fast path (expect 30-60 s/it)")
        return 0

    print("result: using the pure-PyTorch slow path -- this is why SFT runs at ~110 s/it")
    if not fla_ok:
        print("  install: pip install -U fla-core")
    if not conv_ok:
        print("  install: pip install causal-conv1d")
        print("  (if the build fails, see the fallback in docs/setup.md)")
    if fla_ok and conv_ok:
        print("  both installed but the gate is still False: version mismatch.")
        print("  run: python -c \"import fla, causal_conv1d\" to see the import error")
    return 1


if __name__ == "__main__":
    sys.exit(main())
