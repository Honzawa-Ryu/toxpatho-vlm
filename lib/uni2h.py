"""UNI2-h (ViT-H/14, 出力 1536 次元) を共通の置き場からオフラインで読む。toxpatho-uni の lib/uni2h.py から読み込み部分だけを写した。"""
import os

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
EMBED_DIM = 1536


def load_uni2h(hf_hub_cache: str):
    """timm の UNI2-h。重みは hf_hub_cache（HF hub のキャッシュ形式）から読み、ネットワークには出ない。"""
    os.environ["HF_HUB_CACHE"] = hf_hub_cache
    os.environ["HF_HUB_OFFLINE"] = "1"
    import timm
    import torch

    return timm.create_model(
        "hf-hub:MahmoodLab/UNI2-h", pretrained=True, img_size=224, patch_size=14, depth=24, num_heads=24,
        init_values=1e-5, embed_dim=EMBED_DIM, mlp_ratio=2.66667 * 2, num_classes=0, no_embed_class=True,
        mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU, reg_tokens=8, dynamic_img_size=True)
