"""Immich-Gesichtserkennung (Erkennung + Merkmale, insightface-Modelle wie antelopev2) auf der GPU (ROCm).

Nachbau von immich_ml FaceDetector / FaceRecognizer (Immich 3.4, models/facial_recognition): Letterbox auf 640×640
(cv2.resize), SCRFD-Ausgänge dekodieren, NMS (cv2.dnn.NMSBoxes, 0,4), Ausrichtung per Umeyama + cv2.warpAffine auf
112×112. Die Graphen (uint8 NHWC hinein, normalisieren selbst) laufen über onnx_torch.GraphRunner; Vor- und
Nachverarbeitung sind wörtlich Immichs Code, damit Rahmen und Merkmale zu denen des CPU-Dienstes passen.
"""
from __future__ import annotations

import threading
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
import torch

from onnx_torch import GraphRunner

DET_SIZE = 640
ALIGNED_SIZE = 112
DET_STRIDES = (8, 16, 32)
ANCHORS_PER_CELL = 2
ARCFACE_DST = np.array(
    [[38.2946, 51.6963], [73.5318, 51.5014], [56.0252, 71.7366], [41.5493, 92.3655], [70.7299, 92.2041]],
    dtype=np.float32,
)
REC_BATCH_MAX = 16   # Gesichter je Merkmal-Lauf (mehr Gesichter → mehrere Läufe)


def letterbox(image: np.ndarray, size: int = DET_SIZE) -> tuple[np.ndarray, float]:
    height, width = image.shape[:2]
    if height > width:
        new_height, new_width = size, int(size * width / height)
    else:
        new_width, new_height = size, int(size * height / width)
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    cv2.resize(image, (new_width, new_height), dst=canvas[:new_height, :new_width])
    return canvas, new_height / height


@lru_cache(maxsize=len(DET_STRIDES))
def _anchor_centers(size: int, stride: int) -> np.ndarray:
    ys, xs = np.mgrid[: size // stride, : size // stride]
    centers = np.stack([xs, ys], axis=-1, dtype=np.float32).reshape(-1, 2) * stride
    return np.repeat(centers, ANCHORS_PER_CELL, axis=0)


def decode_scrfd(heads: list[np.ndarray], size: int = DET_SIZE):
    """heads: je Bild (anchors, c) in der Reihenfolge scores8/16/32, boxes8/16/32, kps8/16/32."""
    scores, boxes, kps = [], [], []
    for level, stride in enumerate(DET_STRIDES):
        centers = _anchor_centers(size, stride)
        distance = heads[level + len(DET_STRIDES)] * stride
        offsets = heads[level + 2 * len(DET_STRIDES)] * stride
        scores.append(heads[level][:, 0])
        boxes.append(np.concatenate([centers - distance[:, :2], centers + distance[:, 2:]], axis=1))
        kps.append(np.tile(centers, offsets.shape[1] // 2) + offsets)
    return np.concatenate(scores), np.concatenate(boxes), np.concatenate(kps)


def nms(boxes: np.ndarray, scores: np.ndarray, threshold: float = 0.4) -> np.ndarray:
    wh = np.column_stack([boxes[:, 0], boxes[:, 1], boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]])
    keep = cv2.dnn.NMSBoxes(wh.tolist(), scores.tolist(), 0.0, threshold)
    return np.asarray(keep, dtype=np.intp).reshape(-1)


def umeyama(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    src_mean, dst_mean = src.mean(0), dst.mean(0)
    src_c, dst_c = src - src_mean, dst - dst_mean
    cov = dst_c.T @ src_c / len(src)
    u, s, vt = np.linalg.svd(cov)
    d = np.sign(np.linalg.det(u @ vt))
    diag = np.diag([1.0, d])
    rotation = u @ diag @ vt
    scale = np.trace(np.diag(s) @ diag) / (src_c**2).sum() * len(src)
    translation = dst_mean - scale * rotation @ src_mean
    return np.hstack([scale * rotation, translation[:, None]], dtype=np.float32)


class GesichtModell:
    """Ein Immich-Gesichtsmodell (Ordner mit detection/model.onnx und recognition/model.onnx) auf einem torch-Gerät."""

    def __init__(self, ordner: str | Path, device: str = "cuda", det_dtype: torch.dtype = torch.float32,
                 rec_dtype: torch.dtype = torch.float32):
        """fp32 (Standard): Rahmen und Scores gleich der CPU, Merkmale Kosinus >= 0,99998. Erkennung in fp16 verschiebt
        Landmarken (Rahmen ±1 px) und damit die Ausrichtung: Merkmale nur >= 0,9966, bei 15 % Zeitgewinn."""
        self.ordner = Path(ordner)
        self.name = self.ordner.name
        self.det = GraphRunner(str(self.ordner / "detection" / "model.onnx"), device, det_dtype)
        self.rec = GraphRunner(str(self.ordner / "recognition" / "model.onnx"), device, rec_dtype)
        if self.det.input_names != ["image"] or self.rec.input_names != ["image"]:
            raise ValueError(f"unerwartete Eingänge: {self.det.input_names} / {self.rec.input_names}")
        self.lock = threading.Lock()

    # CPU-Teil vor der Erkennung (parallel aufrufbar)
    @staticmethod
    def vorbereiten(rgb: np.ndarray) -> tuple[np.ndarray, float]:
        return letterbox(rgb, DET_SIZE)

    def erkennen(self, canvases: list[np.ndarray]) -> list[list[np.ndarray]]:
        """GPU: Erkennungsgraph für mehrere Letterbox-Bilder → je Bild die 9 Köpfe (anchors, c)."""
        with self.lock:
            heads = self.det.run({"image": np.stack(canvases)})
        return [[h[b] for h in heads] for b in range(len(canvases))]

    @staticmethod
    def auswerten(heads: list[np.ndarray], scale: float, min_score: float) -> dict[str, np.ndarray]:
        scores, boxes, kps = decode_scrfd(heads, DET_SIZE)
        candidates = scores >= min_score
        scores, boxes, kps = scores[candidates], boxes[candidates] / scale, kps[candidates] / scale
        keep = nms(boxes, scores)
        return {"boxes": boxes[keep].round(), "scores": scores[keep], "landmarks": kps[keep].reshape(-1, 5, 2)}

    @staticmethod
    def ausrichten(rgb: np.ndarray, landmarks: np.ndarray) -> np.ndarray:
        crops = np.empty((len(landmarks), ALIGNED_SIZE, ALIGNED_SIZE, 3), dtype=np.uint8)
        for crop, k in zip(crops, landmarks):
            cv2.warpAffine(rgb, umeyama(k, ARCFACE_DST), (ALIGNED_SIZE, ALIGNED_SIZE), dst=crop)
        return crops

    def merkmale(self, crops: np.ndarray) -> np.ndarray:
        """GPU: 112×112-Ausschnitte (n, 112, 112, 3) uint8 → (n, 512), normiert."""
        teile = []
        with self.lock:
            for s in range(0, len(crops), REC_BATCH_MAX):
                teile.append(self.rec.run({"image": crops[s:s + REC_BATCH_MAX]})[0])
        return np.concatenate(teile) if teile else np.empty((0, 512), np.float32)

    def analyse(self, rgb: np.ndarray, min_score: float) -> list[dict]:
        """Ganzer Ablauf für ein Bild (Tests); der Dienst teilt ihn in CPU- und GPU-Schritte auf."""
        canvas, scale = self.vorbereiten(rgb)
        faces = self.auswerten(self.erkennen([canvas])[0], scale, min_score)
        if len(faces["boxes"]) == 0:
            return []
        return antwort(faces, self.merkmale(self.ausrichten(rgb, faces["landmarks"])))


def antwort(faces: dict[str, np.ndarray], embeddings: np.ndarray) -> list[dict]:
    """Wie FaceRecognizer.postprocess; Merkmale als JSON-Text (Immich reicht den String unverändert weiter)."""
    import orjson
    return [
        {"boundingBox": {"x1": float(x1), "y1": float(y1), "x2": float(x2), "y2": float(y2)},
         "embedding": orjson.dumps(e, option=orjson.OPT_SERIALIZE_NUMPY).decode(), "score": float(sc)}
        for (x1, y1, x2, y2), e, sc in zip(faces["boxes"], embeddings, faces["scores"])
    ]
