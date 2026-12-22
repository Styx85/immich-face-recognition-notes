"""CLIP-Encoder für Immich auf der GPU (ROCm), mit Immichs eigener Vor- und Nachverarbeitung.

Nachbau von immich_ml OpenClipVisualEncoder / MClipTextualEncoder (resize 'shortest' + Mittenausschnitt,
uint8-RGB in den Graphen, der selbst normalisiert; Tokenizer aus tokenizer.json mit Padding/Kürzung auf
context_length). Die Graphen laufen über onnx_torch.GraphRunner.
"""
from __future__ import annotations

import json
import os
import threading
from functools import lru_cache
from io import BytesIO
from pathlib import Path

import numpy as np
import orjson
import torch
from PIL import Image, ImageCms
from tokenizers import Tokenizer

from onnx_torch import GraphRunner

_RESAMPLING = {r.name.lower(): r for r in Image.Resampling}
# Immich ab 4.0 rechnet eingebettete Farbprofile (z. B. Display P3) nach sRGB um, 3.x nicht. Muss zum CPU-Dienst passen.
_ICC = os.environ.get("KI_HIP_ICC", "0") == "1"
_SRGB = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))


def serialize(arr: np.ndarray) -> str:
    return orjson.dumps(arr, option=orjson.OPT_SERIALIZE_NUMPY).decode()


def decode(image_bytes: bytes) -> Image.Image:
    img = Image.open(BytesIO(image_bytes))
    img.load()
    icc = img.info.get("icc_profile")
    if img.mode != "RGB":
        img = img.convert("RGB")
    if _ICC and icc:
        img = _nach_srgb(icc).apply_in_place(img)
        img.info.pop("icc_profile", None)
    return img


@lru_cache
def _nach_srgb(icc: bytes) -> ImageCms.ImageCmsTransform:
    return ImageCms.buildTransform(ImageCms.ImageCmsProfile(BytesIO(icc)), _SRGB, "RGB", "RGB")


class ClipModell:
    """Ein Immich-CLIP-Modell (Ordner mit config.json, textual/, visual/) auf einem torch-Gerät."""

    def __init__(self, ordner: str | Path, device: str = "cuda", float_dtype: torch.dtype = torch.float32):
        self.ordner = Path(ordner)
        self.name = self.ordner.name
        cfg = json.loads((self.ordner / "config.json").read_text())
        pre = json.loads((self.ordner / "visual" / "preprocess_cfg.json").read_text())
        size = pre["size"]
        self.size = size[0] if isinstance(size, list) else size
        self.resize_mode = pre.get("resize_mode", "shortest")
        self.resampling = _RESAMPLING[pre["interpolation"].lower()]
        self.visual = GraphRunner(str(self.ordner / "visual" / "model.onnx"), device, float_dtype)
        self.textual = GraphRunner(str(self.ordner / "textual" / "model.onnx"), device, float_dtype)
        if self.visual.input_names != ["image"]:
            raise ValueError(f"unerwartete Eingänge visual: {self.visual.input_names}")
        tok_cfg = json.loads((self.ordner / "textual" / "tokenizer_config.json").read_text())
        ctx = cfg["text_cfg"].get("context_length", 77)
        self.tokenizer = Tokenizer.from_file(str(self.ordner / "textual" / "tokenizer.json"))
        pad_id = self.tokenizer.token_to_id(tok_cfg["pad_token"])
        self.tokenizer.enable_padding(length=ctx, pad_token=tok_cfg["pad_token"], pad_id=pad_id)
        self.tokenizer.enable_truncation(max_length=ctx)
        kw = cfg["text_cfg"].get("tokenizer_kwargs") or {}
        if kw.get("clean") == "canonicalize":
            raise NotImplementedError("canonicalize nicht nachgebaut")
        self.lock = threading.Lock()   # eine GPU, ein Lauf zur Zeit

    def _resize(self, img: Image.Image) -> Image.Image:
        s = self.size
        if self.resize_mode == "squash":
            return img.resize((s, s), resample=self.resampling)
        if img.width < img.height:
            img = img.resize((s, int((img.height / img.width) * s)), resample=self.resampling)
        else:
            img = img.resize((int((img.width / img.height) * s), s), resample=self.resampling)
        left, upper = int((img.size[0] / 2) - (s / 2)), int((img.size[1] / 2) - (s / 2))
        return img.crop((left, upper, left + s, upper + s))

    def bild(self, image_bytes: bytes) -> np.ndarray:
        return self.bild_pil(decode(image_bytes))

    def bild_pil(self, img: Image.Image) -> np.ndarray:
        return self.bilder([self.vorbereiten(img)])[0]

    def vorbereiten(self, img: Image.Image) -> np.ndarray:
        """CPU-Teil: skalieren + Ausschnitt → uint8 (size, size, 3). Parallel aufrufbar."""
        return np.asarray(self._resize(img), dtype=np.uint8)

    def bilder(self, rgbs: list[np.ndarray]) -> np.ndarray:
        """GPU-Teil für mehrere vorbereitete Bilder auf einmal → (n, dim)."""
        with self.lock:
            return self.visual.run({"image": np.stack(rgbs)})[0]

    def text(self, text: str) -> np.ndarray:
        enc = self.tokenizer.encode(" ".join(text.split()))
        feeds = {"input_ids": np.array([enc.ids], dtype=np.int32),
                 "attention_mask": np.array([enc.attention_mask], dtype=np.int32)}
        with self.lock:
            return self.textual.run(feeds)[0][0]
