"""End-to-End-Test: jedes Werkzeug rechnet einmal echt, auf den Beispielbildern der Werkzeuge.

    VGGT     2 Fotos  -> Kameraposen + Tiefenkarten
    MASt3R   2 Fotos  -> Kameraposen + Punktwolke (Sparse Global Alignment)
    TRELLIS  1 Foto   -> Mesh + texturiertes GLB (testet auch nvdiffrast und Gaussians)
    TripoSR  1 Foto   -> Mesh

Aufruf (~5 min, lädt beim ersten Mal ~11 GB Gewichte):
    sbatch job.sbatch python test_tools.py
Ergebnisse in test_ausgabe/ (nicht im Git).
"""
from __future__ import annotations

import time
from pathlib import Path

import torch
from PIL import Image

TOOLS = Path(__file__).resolve().parent / "tools"
AUS = Path(__file__).resolve().parent / "test_ausgabe"
SERIE = [TOOLS / "mast3r/dust3r/croco/assets" / f"Chateau{i}.png" for i in (1, 2)]
FOTO_TRELLIS = TOOLS / "TRELLIS/assets/example_image/T.png"
FOTO_TRIPOSR = TOOLS / "TripoSR/examples/chair.png"


def teste_vggt() -> None:
    from vggt.models.vggt import VGGT
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    modell = VGGT.from_pretrained("facebook/VGGT-1B").cuda().eval()
    bilder = load_and_preprocess_images([str(f) for f in SERIE]).cuda()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        pred = modell(bilder)
    extrinsik, _ = pose_encoding_to_extri_intri(pred["pose_enc"], bilder.shape[-2:])
    print(f"VGGT     {len(SERIE)} Fotos -> Posen {tuple(extrinsik.shape[1:])}, "
          f"Tiefenkarten {tuple(pred['depth'].shape[1:4])}")


def teste_mast3r() -> None:
    from dust3r.image_pairs import make_pairs
    from dust3r.utils.image import load_images
    from mast3r.cloud_opt.sparse_ga import sparse_global_alignment
    from mast3r.model import AsymmetricMASt3R

    modell = AsymmetricMASt3R.from_pretrained(
        "naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric").cuda().eval()
    fotos = [str(f) for f in SERIE]
    paare = make_pairs(load_images(fotos, size=512, verbose=False), scene_graph="complete", symmetrize=True)
    szene = sparse_global_alignment(fotos, paare, str(AUS / "mast3r_cache"), modell,
                                    niter1=100, niter2=100, device="cuda")
    punkte, _, _ = szene.get_dense_pts3d()
    print(f"MASt3R   {len(fotos)} Fotos -> Posen {tuple(szene.get_im_poses().shape)}, "
          f"{sum(len(p) for p in punkte)} Punkte")


def teste_trellis() -> None:
    from trellis.pipelines import TrellisImageTo3DPipeline
    from trellis.utils import postprocessing_utils

    pipeline = TrellisImageTo3DPipeline.from_pretrained("microsoft/TRELLIS-image-large")
    pipeline.cuda()
    ergebnis = pipeline.run(Image.open(FOTO_TRELLIS), seed=1)
    mesh = ergebnis["mesh"][0]
    print(f"TRELLIS  Mesh mit {len(mesh.vertices)} Punkten, {len(mesh.faces)} Dreiecken")
    glb = postprocessing_utils.to_glb(ergebnis["gaussian"][0], mesh, simplify=0.95, texture_size=1024)
    glb.export(AUS / "trellis.glb")


def teste_triposr() -> None:
    import numpy as np
    import rembg
    from tsr.system import TSR
    from tsr.utils import remove_background, resize_foreground

    bild = resize_foreground(remove_background(Image.open(FOTO_TRIPOSR), rembg.new_session()), 0.85)
    rgba = np.asarray(bild).astype(np.float32) / 255
    bild = Image.fromarray(((rgba[..., :3] * rgba[..., 3:] + 0.5 * (1 - rgba[..., 3:])) * 255).astype(np.uint8))
    modell = TSR.from_pretrained("stabilityai/TripoSR", config_name="config.yaml", weight_name="model.ckpt")
    modell.renderer.set_chunk_size(8192)
    modell.cuda()
    with torch.no_grad():
        szene = modell([bild], device="cuda")
    mesh = modell.extract_mesh(szene, has_vertex_color=False, resolution=256)[0]
    mesh.export(AUS / "triposr.obj")
    print(f"TripoSR  Mesh mit {len(mesh.vertices)} Punkten, {len(mesh.faces)} Dreiecken")


def main() -> None:
    AUS.mkdir(exist_ok=True)
    for name, test in (("VGGT", teste_vggt), ("MASt3R", teste_mast3r),
                       ("TRELLIS", teste_trellis), ("TripoSR", teste_triposr)):
        start = time.time()
        test()
        print(f"{name:8s} ok in {time.time() - start:.0f} s, max. GPU-Speicher "
              f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB\n")
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    print(f"Alle Werkzeuge ok, Ergebnisse in {AUS}")


if __name__ == "__main__":
    main()
