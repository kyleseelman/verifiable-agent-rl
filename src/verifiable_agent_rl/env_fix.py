"""Fix CUDA library path conflicts with PyTorch."""

from __future__ import annotations

import os


def fix_cuda_library_path() -> None:
    """
    Unset LD_LIBRARY_PATH so PyTorch loads its bundled cuBLAS libraries.

    Container images often set LD_LIBRARY_PATH to system CUDA paths
    (/usr/local/cuda/lib64, /lib64, etc.). Mixing those with PyTorch's
    nvidia-* wheels causes CUBLAS_STATUS_INVALID_VALUE on matrix ops.
    """
    os.environ.pop("LD_LIBRARY_PATH", None)
