"""Schnelltest: Sind alle Werkzeuge importierbar und laufen die CUDA-Erweiterungen?

Aufruf (im Container, auf einem GPU-Knoten, nach `source activate.sh`):  python check_env.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from importlib import metadata
from pathlib import Path

import numpy as np
import open3d
import torch
import xformers
import xformers.ops
from mast3r.model import AsymmetricMASt3R  # noqa: F401
from torchmcubes import marching_cubes
from trellis.pipelines import TrellisImageTo3DPipeline  # noqa: F401
from tsr.system import TSR  # noqa: F401
from vggt.models.vggt import VGGT  # noqa: F401

TOOLS = Path(__file__).resolve().parent / "tools"


def paket_commit(paket: str) -> str:
    """Git-Commit eines aus Git installierten Pakets."""
    herkunft = json.loads(metadata.distribution(paket).read_text("direct_url.json") or "{}")
    return herkunft.get("vcs_info", {}).get("commit_id", "?")[:7]


def repo_commit(ordner: str) -> str:
    """Git-Commit eines nach tools/ geklonten Repos."""
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], check=False, capture_output=True,
                          text=True, cwd=TOOLS / ordner).stdout.strip()


print(f"Python       {sys.version.split()[0]}")
print(f"torch        {torch.__version__} (CUDA {torch.version.cuda})")
print(f"VGGT         git {paket_commit('vggt')}")
print(f"MASt3R       git {repo_commit('mast3r')}")
print(f"TRELLIS      git {repo_commit('TRELLIS')}")
print(f"TripoSR      git {repo_commit('TripoSR')}")
print(f"open3d       {open3d.__version__}")
print(f"xformers     {xformers.__version__}")
print(f"spconv       {metadata.version('spconv-cu126')}")
print(f"kaolin       {metadata.version('kaolin')}")
print(f"numpy        {np.__version__}")

if not torch.cuda.is_available():
    sys.exit("FEHLER: keine GPU sichtbar (Job mit --gpus=1 starten)")
print(f"GPU          {torch.cuda.get_device_name(0)}")

# Selbst kompilierte bzw. CUDA-abhängige Erweiterungen kurz auf der GPU ausführen
x = torch.linspace(-1, 1, 64, device="cuda")
v, _ = marching_cubes(torch.stack(torch.meshgrid(x, x, x, indexing="ij")).norm(dim=0), 0.5)
print("torchmcubes  ok")

import nvdiffrast.torch as dr

dr.RasterizeCudaContext()
print("nvdiffrast   ok")

import diff_gaussian_rasterization  # noqa: F401

print("diff-gauss   ok")

import spconv.pytorch as spconv

merkmale = torch.randn(10, 4, device="cuda")
indizes = torch.cat([torch.zeros(10, 1), torch.randint(0, 8, (10, 3))], 1).int().cuda()
spconv.SubMConv3d(4, 4, 3).cuda()(spconv.SparseConvTensor(merkmale, indizes, [8, 8, 8], 1))
print("spconv       ok")

from models.curope import cuRoPE2D  # noqa: F401  (croco aus MASt3R, nach Import von mast3r im Pfad)

print("curope       ok")

q = torch.randn(1, 16, 2, 32, device="cuda", dtype=torch.float16)
xformers.ops.memory_efficient_attention(q, q, q)
print("xformers     ok")

print("\nUmgebung ok")
