#!/usr/bin/env python

import os
import sys
import pathlib
import torch

BASE = pathlib.Path(__file__).parents[1].resolve()
LIB_HOME = BASE / "lib"
DATA_HOME = BASE / "data"
MODEL_HOME = BASE / "model"

DTYPE = torch.get_default_dtype()
EPS = 1e-6


def get_default_device() -> torch.device:
    # torch from PyPI is CUDA-enabled while dgl from PyPI is CPU-only, so
    # torch.cuda.is_available() alone is not enough to know that a graph can be
    # moved to the GPU.
    if not torch.cuda.is_available():
        return torch.device("cpu")
    try:
        import dgl

        dgl.graph(([0], [0])).to("cuda")
    except Exception:
        sys.stderr.write(
            "WARNING: CUDA is available to PyTorch but not to DGL (CPU-only DGL build); "
            "running on CPU. See the README for installing a CUDA build of DGL.\n"
        )
        return torch.device("cpu")
    return torch.device("cuda")
