"""Gesichtserkennung GPU (gesichter_gpu.py) gegen Immichs CPU-Dienst: gleiche Gesichter, Rahmen, Merkmale, Zeit.
Aufruf: python gesichter_vergleich.py <ml-url> <bilder-ordner> [fp32|fp16] [modell=antelopev2]
(ohne fp32/fp16: Erkennung fp16, Merkmale fp32)
Für jedes Bild: CPU-Antwort über /predict (minScore 0,7 wie Immich), GPU lokal; Gesichter per IoU >= 0,5 gepaart.
Mit Immich ab 4.0 wie der Dienst mit KI_HIP_ICC=1 aufrufen (Farbprofile nach sRGB).
"""
import json
import os
import sys
import time
import urllib.request
import uuid
from pathlib import Path

import numpy as np
import torch

from clip_gpu import decode
from gesichter_gpu import GesichtModell

URL, ORDNER = sys.argv[1].rstrip("/"), Path(sys.argv[2])
GENAU = "fp16" if "fp16" in sys.argv[3:] else "fp32" if "fp32" in sys.argv[3:] else "standard"
MODELL = next((a.split("=", 1)[1] for a in sys.argv[3:] if a.startswith("modell=")), "antelopev2")
MIN_SCORE = 0.7


def cpu(data: bytes) -> list[dict]:
    b = uuid.uuid4().hex
    entries = {"facial-recognition": {"detection": {"modelName": MODELL, "options": {"minScore": MIN_SCORE}},
                                      "recognition": {"modelName": MODELL, "options": {}}}}
    body = (f"--{b}\r\nContent-Disposition: form-data; name=\"entries\"\r\n\r\n").encode() + json.dumps(entries).encode() + (
        f"\r\n--{b}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"x.jpg\"\r\n"
        "Content-Type: image/jpeg\r\n\r\n").encode() + data + f"\r\n--{b}--\r\n".encode()
    r = urllib.request.Request(URL + "/predict", data=body, headers={"Content-Type": f"multipart/form-data; boundary={b}"})
    return json.loads(urllib.request.urlopen(r, timeout=600).read())["facial-recognition"]


def box(f):
    b = f["boundingBox"]
    return b["x1"], b["y1"], b["x2"], b["y2"]


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


def vec(f):
    return np.array(json.loads(f["embedding"]), np.float32)   # roh: Länge wird mitverglichen


t = time.time()
dt = {"fp16": (torch.float16, torch.float16), "fp32": (torch.float32, torch.float32)}.get(GENAU, (torch.float16, torch.float32))
m = GesichtModell(Path(os.environ.get("KI_HIP_GESICHTER", "/srv/ki-hip/gesichter")) / MODELL, "cuda", *dt)
print(f"{MODELL} geladen in {time.time() - t:.1f} s ({GENAU})", flush=True)
bilder = sorted(p for p in ORDNER.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".webp", ".png"))
rgb0 = np.asarray(decode(bilder[0].read_bytes()))
for _ in range(2):
    m.analyse(rgb0, MIN_SCORE)   # aufwärmen
torch.cuda.synchronize()

n_cpu = n_gpu = n_paar = 0
kos, rahmen, scores, t_cpu, t_gpu, abweichung, normen, laengen = [], [], [], 0.0, 0.0, [], [], []
for p in bilder:
    data = p.read_bytes()
    t = time.time()
    c = cpu(data)
    t_cpu += time.time() - t
    t = time.time()
    rgb = np.asarray(decode(data))
    g = m.analyse(rgb, MIN_SCORE)
    t_gpu += time.time() - t
    n_cpu, n_gpu = n_cpu + len(c), n_gpu + len(g)
    frei = list(range(len(g)))
    for fc in c:
        beste = max(frei, key=lambda j: iou(box(fc), box(g[j])), default=None)
        if beste is None or iou(box(fc), box(g[beste])) < 0.5:
            abweichung.append(f"{p.name}: CPU-Gesicht {box(fc)} score {fc['score']:.3f} fehlt auf der GPU")
            continue
        frei.remove(beste)
        n_paar += 1
        a, b = vec(fc), vec(g[beste])
        kos.append(float(a @ b / np.linalg.norm(a) / np.linalg.norm(b)))
        normen.append(abs(float(np.linalg.norm(a) - np.linalg.norm(b))))
        laengen.append(float(np.linalg.norm(a)))
        rahmen.append(max(abs(a - b) for a, b in zip(box(fc), box(g[beste]))))
        scores.append(abs(fc["score"] - g[beste]["score"]))
    for j in frei:
        abweichung.append(f"{p.name}: GPU-Gesicht {box(g[j])} score {g[j]['score']:.3f} fehlt auf der CPU")

kos, rahmen, scores = np.array(kos), np.array(rahmen), np.array(scores)
print(f"{len(bilder)} Bilder: Gesichter CPU {n_cpu}, GPU {n_gpu}, gepaart {n_paar}")
if n_paar:
    print(f"Kosinus Merkmale: min {kos.min():.6f}, Median {np.median(kos):.6f}; Rahmen max. Abweichung {rahmen.max():.0f} px "
          f"(Median {np.median(rahmen):.0f}); Score max. Abweichung {scores.max():.4f}; Vektorlänge CPU "
          f"{min(laengen):.4f}–{max(laengen):.4f}, max. Differenz {max(normen):.2e}")
print(f"Zeit je Bild: CPU-Dienst {t_cpu / len(bilder) * 1000:.0f} ms (über Netz), GPU {t_gpu / len(bilder) * 1000:.0f} ms (lokal)")
for a in abweichung:
    print("ABWEICHUNG", a)
