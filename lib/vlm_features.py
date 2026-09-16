"""Model registry + feature-extraction adapters for the Linear Probe embedding study.

Every extractor exposes the same interface so extract_patch_embeddings/experiment.py
can iterate models generically without per-model branching in the experiment script:

    ExtractorCls, kwargs = MODEL_REGISTRY[model_key]
    extractor = ExtractorCls(device=device, **kwargs)
    extractor.load()
    features: dict[str, np.ndarray] = extractor.extract_one(pil_image)

`features` keys follow the `<source>_<pooling>` convention from docs/plan.md 5.1:
  - "vision_cls": ViT [CLS] token output (only for architectures that have one).
  - "vision_gap": Global Average Pooling over vision-encoder patch tokens (all models).
  - "llm_avg":    Average pooling over the LLM's final hidden states at the image-token
                  positions only (VLMs with an integrated LLM decoder only).

Not every model produces every key (e.g. SigLIP-based vision towers have no [CLS]
token, so "vision_cls" is simply absent) -- FEATURE_KEYS_BY_MODEL documents which
keys to expect per registry entry, and eval_linear_probe/experiment.py uses it to
skip (model, pooling) combinations that don't exist rather than erroring.

CAVEATS (documented instead of hidden): CONCH/UNI are gated HF repos requiring
license acceptance with an institutional email (see huggingface.co/MahmoodLab/CONCH
and /UNI) and an HF_TOKEN with access. The `model.visual.trunk` attribute path used
for CONCH below follows open_clip's TimmModel wrapping convention as of the model
card's published loading snippet; it was not runnable in this sandbox (no gated
access / no network), so verify it once you have access -- if it raises
AttributeError, `print(model.visual)` to find the actual trunk submodule.
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np
import torch
from PIL import Image

# ---------------------------------------------------------------------------
# Base interface
# ---------------------------------------------------------------------------


class BaseExtractor:
    def __init__(self, device: str = "cuda", **kwargs):
        self.device = device
        self.model = None

    def load(self) -> None:
        raise NotImplementedError

    @torch.inference_mode()
    def extract_one(self, image: Image.Image) -> dict[str, np.ndarray]:
        raise NotImplementedError


def _split_cls_gap(tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """tokens: (1, 1+N, D) with the [CLS] token at position 0."""
    cls = tokens[:, 0]
    gap = tokens[:, 1:].mean(dim=1)
    return cls.squeeze(0), gap.squeeze(0)


def _to_numpy(t: torch.Tensor) -> np.ndarray:
    return t.detach().float().cpu().numpy()


# ---------------------------------------------------------------------------
# Pathology foundation models (ViT encoders with a [CLS] token)
# ---------------------------------------------------------------------------


class CONCHExtractor(BaseExtractor):
    """MahmoodLab/CONCH (ViT-B/16, open_clip_custom). Gated HF repo."""

    def __init__(self, device: str = "cuda", hf_repo: str = "hf_hub:MahmoodLab/conch", **kwargs):
        super().__init__(device, **kwargs)
        self.hf_repo = hf_repo

    def load(self) -> None:
        from conch.open_clip_custom import create_model_from_pretrained

        model, preprocess = create_model_from_pretrained(
            "conch_ViT-B-16", self.hf_repo, hf_auth_token=os.environ.get("HF_TOKEN")
        )
        self.model = model.to(self.device).eval()
        self.preprocess = preprocess
        try:
            self.trunk = self.model.visual.trunk
        except AttributeError as e:
            raise RuntimeError(
                "CONCHExtractor: model.visual.trunk not found -- open_clip's internal "
                "wrapping may differ from what this code assumes. Inspect "
                "print(model.visual) and update lib/vlm_features.py."
            ) from e

    @torch.inference_mode()
    def extract_one(self, image: Image.Image) -> dict[str, np.ndarray]:
        x = self.preprocess(image).unsqueeze(0).to(self.device)
        tokens = self.trunk.forward_features(x)
        cls, gap = _split_cls_gap(tokens)
        return {"vision_cls": _to_numpy(cls), "vision_gap": _to_numpy(gap)}


class UNIExtractor(BaseExtractor):
    """MahmoodLab/UNI (ViT-L/16, timm). Gated HF repo."""

    def load(self) -> None:
        import timm
        from timm.data import resolve_data_config
        from timm.data.transforms_factory import create_transform

        self.model = timm.create_model(
            "hf-hub:MahmoodLab/uni", pretrained=True, init_values=1e-5, dynamic_img_size=True
        )
        self.model = self.model.to(self.device).eval()
        self.transform = create_transform(**resolve_data_config(self.model.pretrained_cfg, model=self.model))

    @torch.inference_mode()
    def extract_one(self, image: Image.Image) -> dict[str, np.ndarray]:
        x = self.transform(image).unsqueeze(0).to(self.device)
        tokens = self.model.forward_features(x)
        cls, gap = _split_cls_gap(tokens)
        return {"vision_cls": _to_numpy(cls), "vision_gap": _to_numpy(gap)}


# ---------------------------------------------------------------------------
# General-purpose baselines
# ---------------------------------------------------------------------------


class CLIPExtractor(BaseExtractor):
    """Natural-image CLIP (has a [CLS] token)."""

    def __init__(self, device: str = "cuda", model_id: str = "openai/clip-vit-base-patch32", **kwargs):
        super().__init__(device, **kwargs)
        self.model_id = model_id

    def load(self) -> None:
        from transformers import CLIPImageProcessor, CLIPModel

        self.model = CLIPModel.from_pretrained(self.model_id).to(self.device).eval()
        self.processor = CLIPImageProcessor.from_pretrained(self.model_id)

    @torch.inference_mode()
    def extract_one(self, image: Image.Image) -> dict[str, np.ndarray]:
        pixel_values = self.processor(images=image, return_tensors="pt")["pixel_values"].to(self.device)
        tokens = self.model.vision_model(pixel_values=pixel_values).last_hidden_state
        cls, gap = _split_cls_gap(tokens)
        return {"vision_cls": _to_numpy(cls), "vision_gap": _to_numpy(gap)}


class SiglipExtractor(BaseExtractor):
    """SigLIP vision tower. No [CLS] token -- only vision_gap is produced."""

    def __init__(self, device: str = "cuda", model_id: str = "google/siglip-base-patch16-224", **kwargs):
        super().__init__(device, **kwargs)
        self.model_id = model_id

    def load(self) -> None:
        from transformers import SiglipImageProcessor, SiglipModel

        self.model = SiglipModel.from_pretrained(self.model_id).to(self.device).eval()
        self.processor = SiglipImageProcessor.from_pretrained(self.model_id)

    @torch.inference_mode()
    def extract_one(self, image: Image.Image) -> dict[str, np.ndarray]:
        pixel_values = self.processor(images=image, return_tensors="pt")["pixel_values"].to(self.device)
        tokens = self.model.vision_model(pixel_values=pixel_values).last_hidden_state
        gap = tokens.mean(dim=1).squeeze(0)
        return {"vision_gap": _to_numpy(gap)}


# ---------------------------------------------------------------------------
# General-purpose VLMs (SigLIP-family vision tower + integrated LLM decoder)
# ---------------------------------------------------------------------------


class HFVLMExtractor(BaseExtractor):
    """Generic adapter for transformers *ForConditionalGeneration VLMs
    (Gemma 3, PaliGemma 2) via the AutoModelForImageTextToText / AutoProcessor
    interface.

    Vision tower: obtained via model.get_image_features(pixel_values) --
    SigLIP-based, so no [CLS] token (vision_gap only; see docs/plan.md 5.1).

    LLM final layer: a full forward pass with a fixed prompt
    (llm_prompt, identical for every patch -- see docs/plan.md 5.1), pooling
    the last hidden_states layer over the image-token positions only
    (identified via config.image_token_index / image_token_id). This is
    NOT directly comparable to the ViT vision towers' bidirectional
    attention (causal-mask limitation, documented in docs/plan.md 5.1).
    """

    def __init__(
        self,
        device: str = "cuda",
        model_id: str = "",
        llm_prompt: str = "Extract features for pathology tissue classification.",
        dtype: torch.dtype = torch.bfloat16,
        depth_fractions: Optional[list[float]] = None,
        alt_prompts: Optional[list[str]] = None,
        **kwargs,
    ):
        super().__init__(device, **kwargs)
        self.model_id = model_id
        self.llm_prompt = llm_prompt
        self.dtype = dtype
        # Relative depths (0-1] of the LLM stack to additionally pool image
        # tokens from, e.g. 0.5 -> the middle layer. The final layer is always
        # emitted as `llm_avg`; each extra depth adds `llm_avg_d{pct}`.
        # Motivation: a final layer is specialized for next-token prediction,
        # so it can discard visual detail that mid-stack layers still carry.
        # Without this we cannot tell "the causal mask destroyed the signal"
        # apart from "the last layer stopped representing it".
        self.depth_fractions = depth_fractions or []
        # Extra prompts, final layer only, as `llm_avg_p{i}` (1-indexed).
        # Guards the main finding against "you just picked a bad prompt".
        self.alt_prompts = alt_prompts or []

    def load(self) -> None:
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = (
            AutoModelForImageTextToText.from_pretrained(self.model_id, dtype=self.dtype)
            .to(self.device)
            .eval()
        )
        self.image_token_id: Optional[int] = getattr(
            self.model.config, "image_token_index", None
        ) or getattr(self.model.config, "image_token_id", None)
        if self.image_token_id is None:
            raise RuntimeError(
                f"HFVLMExtractor: could not find image_token_index/image_token_id "
                f"on config for {self.model_id!r}; inspect model.config manually."
            )

    def _prepare(self, image: Image.Image, prompt: str):
        # Gemma3Processor requires one boi_token per image already present in the
        # text (it expands each occurrence into the full image-token sequence);
        # PaliGemmaProcessor instead prepends its own image tokens unconditionally
        # and has no boi_token attribute, so this is a no-op for it.
        boi_token = getattr(self.processor, "boi_token", None)
        if boi_token and boi_token not in prompt:
            prompt = f"{boi_token} {prompt}"
        return self.processor(images=image, text=prompt, return_tensors="pt").to(
            self.model.device
        )

    def _image_mask(self, inputs):
        mask = inputs["input_ids"][0] == self.image_token_id
        if not mask.any():
            raise RuntimeError(
                f"HFVLMExtractor: no image tokens (id={self.image_token_id}) found in "
                f"input_ids for {self.model_id!r}."
            )
        return mask

    @torch.inference_mode()
    def extract_one(self, image: Image.Image) -> dict[str, np.ndarray]:
        inputs = self._prepare(image, self.llm_prompt)

        vision_out = self.model.get_image_features(pixel_values=inputs["pixel_values"])
        vision_tokens = getattr(vision_out, "last_hidden_state", vision_out)
        vision_gap = vision_tokens.mean(dim=1).squeeze(0)

        outputs = self.model(**inputs, output_hidden_states=True)
        image_mask = self._image_mask(inputs)

        feats = {
            "vision_gap": _to_numpy(vision_gap),
            "llm_avg": _to_numpy(outputs.hidden_states[-1][0][image_mask].mean(dim=0)),
        }

        # hidden_states[0] is the embedding output, so the n transformer layers
        # are indices 1..n; a fraction f maps to layer round(f*n), clamped to >=1.
        n_layers = len(outputs.hidden_states) - 1
        for frac in self.depth_fractions:
            idx = max(1, min(n_layers, round(frac * n_layers)))
            key = f"llm_avg_d{int(round(frac * 100)):02d}"
            feats[key] = _to_numpy(outputs.hidden_states[idx][0][image_mask].mean(dim=0))

        for i, alt in enumerate(self.alt_prompts, start=1):
            alt_inputs = self._prepare(image, alt)
            alt_out = self.model(**alt_inputs, output_hidden_states=True)
            alt_mask = self._image_mask(alt_inputs)
            feats[f"llm_avg_p{i}"] = _to_numpy(
                alt_out.hidden_states[-1][0][alt_mask].mean(dim=0)
            )

        return feats


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

MODEL_REGISTRY: dict[str, tuple[type[BaseExtractor], dict]] = {
    "conch": (CONCHExtractor, {}),
    "uni": (UNIExtractor, {}),
    "clip-vit-b": (CLIPExtractor, {"model_id": "openai/clip-vit-base-patch32"}),
    "siglip-vit-b": (SiglipExtractor, {"model_id": "google/siglip-base-patch16-224"}),
    "gemma3-4b": (HFVLMExtractor, {"model_id": "google/gemma-3-4b-it"}),
    "gemma3-12b": (HFVLMExtractor, {"model_id": "google/gemma-3-12b-it"}),
    "paligemma2-3b": (HFVLMExtractor, {"model_id": "google/paligemma2-3b-pt-224"}),
    "paligemma2-10b": (HFVLMExtractor, {"model_id": "google/paligemma2-10b-pt-224"}),
    # Follow-up probe on the "LLM final layer loses to the vision tower" result:
    # same model, but also pooling image tokens from three mid-stack depths and
    # re-running the final layer under three alternative prompts. Everything
    # here is extracted in one pass over the same patches, so vision_gap /
    # llm_avg / the depth series / the prompt series are directly comparable.
    "paligemma2-3b-probe": (
        HFVLMExtractor,
        {
            "model_id": "google/paligemma2-3b-pt-224",
            "depth_fractions": [0.25, 0.50, 0.75],
            "alt_prompts": [
                "",
                "Describe the tissue.",
                "What organ is shown in this histopathology image?",
            ],
        },
    ),
}

# Which feature keys each registry entry is expected to produce, so
# eval_linear_probe/experiment.py can skip nonexistent (model, pooling)
# combinations (e.g. "vision_cls" for siglip-vit-b) instead of erroring.
FEATURE_KEYS_BY_MODEL: dict[str, list[str]] = {
    "conch": ["vision_cls", "vision_gap"],
    "uni": ["vision_cls", "vision_gap"],
    "clip-vit-b": ["vision_cls", "vision_gap"],
    "siglip-vit-b": ["vision_gap"],
    "gemma3-4b": ["vision_gap", "llm_avg"],
    "gemma3-12b": ["vision_gap", "llm_avg"],
    "paligemma2-3b": ["vision_gap", "llm_avg"],
    "paligemma2-10b": ["vision_gap", "llm_avg"],
    "paligemma2-3b-probe": [
        "vision_gap",
        "llm_avg",                      # final layer, main prompt
        "llm_avg_d25", "llm_avg_d50", "llm_avg_d75",   # mid-stack depths
        "llm_avg_p1", "llm_avg_p2", "llm_avg_p3",      # final layer, alt prompts
    ],
}


def build_extractor(model_key: str, device: str = "cuda") -> BaseExtractor:
    if model_key not in MODEL_REGISTRY:
        raise KeyError(f"Unknown model_key {model_key!r}; choices: {sorted(MODEL_REGISTRY)}")
    cls, kwargs = MODEL_REGISTRY[model_key]
    return cls(device=device, **kwargs)
