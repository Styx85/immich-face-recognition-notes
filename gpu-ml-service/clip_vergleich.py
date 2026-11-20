"""Vergleich GPU (onnx_torch) gegen Immichs CPU-Dienst: gleiche Bilder/Texte, Kosinus der Vektoren.

Aufruf: python clip_vergleich.py <immich-ml-url> <bilderordner> [fp16]
"""
import glob
import json
import sys
import time
import urllib.request
import uuid

import numpy as np
import torch

from clip_gpu import ClipModell

URL, ORDNER = sys.argv[1], sys.argv[2]
DT = torch.float16 if len(sys.argv) > 3 and sys.argv[3] == "fp16" else torch.float32
MODELL = "XLM-Roberta-Large-Vit-B-16Plus"
TEXTE = ["Hund", "Strand und Meer", "Geburtstagskuchen mit Kerzen", "Weihnachtsbaum", "Kinder spielen im Garten",
         "Rechnung oder Dokument", "a dog on the beach", "Sonnenuntergang über den Bergen", "Fahrrad", "Hochzeit"]


def cpu(entries, image=None, text=None):
    b = uuid.uuid4().hex
    body = b""
    def feld(n, w, datei=False):
        nonlocal body
        body += (f"--{b}\r\nContent-Disposition: form-data; name=\"{n}\"" + ("; filename=\"x.jpg\"\r\nContent-Type: image/jpeg" if datei else "")).encode() + b"\r\n\r\n" + w + b"\r\n"
    feld("entries", json.dumps(entries).encode())
    if image is not None:
        feld("image", image, True)
    if text is not None:
        feld("text", text.encode())
    body += f"--{b}--\r\n".encode()
    r = urllib.request.Request(URL + "/predict", data=body, headers={"Content-Type": f"multipart/form-data; boundary={b}"})
    return np.array(json.loads(json.loads(urllib.request.urlopen(r, timeout=300).read())["clip"]), dtype=np.float32)


t0 = time.time()
m = ClipModell(f"/srv/ki-hip/modelle/{MODELL}", "cuda", DT)
print(f"geladen in {time.time() - t0:.1f} s ({DT})", flush=True)
bilder = sorted(glob.glob(ORDNER + "/*.jpg"))
kos, tg, tc = [], 0.0, 0.0
for p in bilder:
    data = open(p, "rb").read()
    t = time.time(); g = m.bild(data); tg += time.time() - t
    t = time.time(); c = cpu({"clip": {"visual": {"modelName": MODELL, "options": {}}}}, image=data); tc += time.time() - t
    kos.append(float(g @ c / (np.linalg.norm(g) * np.linalg.norm(c))))
print(f"Bilder: {len(bilder)}, Kosinus min {min(kos):.6f} mittel {np.mean(kos):.6f}; GPU {tg / len(bilder) * 1000:.0f} ms/Bild, CPU-Dienst {tc / len(bilder) * 1000:.0f} ms/Bild", flush=True)
kt = []
for s in TEXTE:
    g = m.text(s)
    c = cpu({"clip": {"textual": {"modelName": MODELL, "options": {"language": "de"}}}}, text=s)
    kt.append(float(g @ c / (np.linalg.norm(g) * np.linalg.norm(c))))
print(f"Texte: {len(TEXTE)}, Kosinus min {min(kt):.6f} mittel {np.mean(kt):.6f}")
# Rangfolge: findet die GPU-Suche dieselben besten Bilder?
G = np.stack([m.bild(open(p, "rb").read()) for p in bilder])
C = np.stack([cpu({"clip": {"visual": {"modelName": MODELL, "options": {}}}}, image=open(p, "rb").read()) for p in bilder])
gleich = 0
for s in TEXTE:
    tg_, tc_ = m.text(s), cpu({"clip": {"textual": {"modelName": MODELL, "options": {}}}}, text=s)
    gleich += int(np.argmax(G @ tg_) == np.argmax(C @ tc_))
print(f"bester Treffer gleich bei {gleich}/{len(TEXTE)} Texten")
