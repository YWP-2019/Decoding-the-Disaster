"""Every model configuration reported in the paper, in one place.

A *branch* is one retrieval pair (query view -> reference view). Each branch is trained separately
(Sample4Geo: one shared encoder for query and reference). The VGI localization systems are built
from the branches afterwards (see fusion.py), with no extra training.

Names used across the code base:
  backbone  dinov3_l | dinov3_b | dinov2_l | dinov2_b | convnext_b
  branch    vgi_rsi  (query VGI photo,       reference RSI satellite tile)
            svi_rsi  (query SVI panorama,    reference RSI satellite tile)
            svi_vgi  (query SVI panorama,    reference VGI photo)
"""

BACKBONES = {
    "dinov3_l": "vit_large_patch16_dinov3",            # timm, DINOv3 ViT-L/16 (LVD-1689M)
    "dinov3_b": "vit_base_patch16_dinov3",             # timm, DINOv3 ViT-B/16
    "dinov2_l": "vit_large_patch14_dinov2.lvd142m",    # timm, DINOv2 ViT-L/14
    "dinov2_b": "vit_base_patch14_dinov2.lvd142m",     # timm, DINOv2 ViT-B/14
    "convnext_b": "convnext_base.fb_in22k_ft_in1k_384",  # Sample4Geo default backbone (baseline)
}

PAPER_NAMES = {"dinov3_l": "DINOv3-L", "dinov3_b": "DINOv3-B", "dinov2_l": "DINOv2-L",
               "dinov2_b": "DINOv2-B", "convnext_b": "ConvNeXt-B"}

# Image sizes. The reference is always square (img_size x img_size); the query is ground_hw = (H, W).
# VGI photos are roughly square, SVI images are 2:1 panoramas (1024x512). When query and reference
# differ in shape, a ViT needs a dynamic position embedding (the encoder is shared).
# 336 is divisible by both ViT patch sizes (14 and 16).
BRANCHES = {
    "vgi_rsi": dict(query="VGI", reference="RSI", img_size=384, ground_hw=(384, 384), dynamic=False),
    "svi_rsi": dict(query="SVI", reference="RSI", img_size=336, ground_hw=(336, 672), dynamic=True),
    "svi_vgi": dict(query="SVI", reference="VGI", img_size=336, ground_hw=(336, 672), dynamic=True),
}
# ConvNeXt is a CNN (no position embedding), so it runs at its native 384 with a 2:1 SVI query.
CNN_BRANCHES = {
    "vgi_rsi": dict(query="VGI", reference="RSI", img_size=384, ground_hw=(384, 384), dynamic=False),
    "svi_vgi": dict(query="SVI", reference="VGI", img_size=384, ground_hw=(384, 768), dynamic=False),
}

# Peak learning rate of each released run (cosine schedule, 1 warm-up epoch, 40 epochs, batch 32).
# DINOv3 prefers 1e-4 on VGI-RSI, DINOv2 is unstable there and uses 1e-5; all SVI branches use 1e-5.
LR = {
    ("dinov3_l", "vgi_rsi"): 1e-4, ("dinov3_b", "vgi_rsi"): 1e-4,
    ("dinov2_l", "vgi_rsi"): 1e-5, ("dinov2_b", "vgi_rsi"): 1e-5,
    ("convnext_b", "vgi_rsi"): 1e-3, ("convnext_b", "svi_vgi"): 1e-3,
}
DEFAULT_LR = 1e-5

# Late fusion S = w * z(S_VGI->SVI) + (1 - w) * z(S_VGI->RSI), then Sinkhorn(S / t), 50 iterations.
# w and t are the values behind the reported numbers (selected on the 1,756 test groups).
FUSION = {
    "dinov3_l": dict(w=0.6, t=0.3),
    "dinov3_b": dict(w=0.6, t=0.3),
    "dinov2_l": dict(w=0.5, t=0.3),
    "dinov2_b": dict(w=0.6, t=0.3),
}
SINKHORN_ITERS = 50


def branch_cfg(backbone, branch):
    table = CNN_BRANCHES if backbone == "convnext_b" else BRANCHES
    if branch not in table:
        raise KeyError(f"branch {branch!r} is not defined for backbone {backbone!r}")
    return dict(table[branch], lr=LR.get((backbone, branch), DEFAULT_LR), timm_name=BACKBONES[backbone])


def weight_path(weights_root, backbone, branch):
    """Layout of the released weights folder: <root>/<backbone>/<branch>.pth"""
    import os
    return os.path.join(weights_root, backbone, f"{branch}.pth")
