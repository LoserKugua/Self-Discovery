#!/usr/bin/env python
"""Verify flash-attn actually executes on this GPU (not just imports).

    python scripts/checks/check_flash_attn.py

`import flash_attn` succeeds even when the sm_120 kernels were not compiled; the
failure only appears on the first forward pass:
    RuntimeError: CUDA error: no kernel image is available for execution on the device
So this runs a real causal attention forward and backward.
"""

from __future__ import annotations

import sys


def main() -> int:
    import torch

    print(f"torch {torch.__version__} (cuda {torch.version.cuda})")
    if not torch.cuda.is_available():
        print("CUDA is not available")
        return 1
    major, minor = torch.cuda.get_device_capability(0)
    print(f"gpu0  {torch.cuda.get_device_name(0)}  sm_{major}{minor}")

    try:
        import flash_attn
        import flash_attn_2_cuda  # noqa: F401  compiled extension
    except ImportError as exc:
        print(f"\n[FAIL] import failed: {exc}")
        print("  install: WITH_FLASH_ATTN=1 bash scripts/setup/install_swift_env.sh")
        return 1

    print(f"flash_attn {flash_attn.__version__}")

    try:
        q = torch.randn(1, 2048, 8, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        out = flash_attn.flash_attn_func(q, k, v, causal=True)
        out.float().mean().backward()
        torch.cuda.synchronize()
    except Exception as exc:  # noqa: BLE001
        print(f"\n[FAIL] forward/backward failed: {type(exc).__name__}: {exc}")
        if "no kernel image" in str(exc):
            print("  -> sm_%d%d kernels are missing; rebuild with TORCH_CUDA_ARCH_LIST='%d.%d'"
                  % (major, minor, major, minor))
        return 1

    print(f"\n[ OK ] forward {tuple(out.shape)} and backward both work")
    print("       SFT can use --attn_impl flash_attn (the lora scripts pick it automatically)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
