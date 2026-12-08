# SPDX-License-Identifier: MIT
# Copyright (c) 2026 sfxnz.
"""O6: DFlash2 Hot-Path CUDA + PTX/SASS loader for sm_121a."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import torch

_EXT = None


def load_dflash2_ext():
    global _EXT
    if _EXT is not None:
        return _EXT
    so_path = Path(__file__).resolve().parent / "dflash2_sm121_ext.so"
    if so_path.is_file():
        spec = importlib.util.spec_from_file_location("dflash2_sm121_ext", str(so_path))
        if spec is not None and spec.loader is not None:
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _EXT = mod
            return _EXT
    from torch.utils.cpp_extension import load

    here = Path(__file__).resolve().parent
    cu_path = here / "dflash2_sm121.cu"
    cc = torch.cuda.get_device_capability(0)
    arch = f"sm_{cc[0]}{cc[1]}a" if cc[0] >= 10 else f"sm_{cc[0]}{cc[1]}"
    _EXT = load(
        name="dflash2_sm121_ext",
        sources=[str(cu_path)],
        extra_cuda_cflags=["-std=c++20", "-O3", f"-arch={arch}", "--use_fast_math"],
        verbose=False,
    )
    return _EXT
