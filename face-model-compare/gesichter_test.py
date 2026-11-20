"""Vergleich der Immich-Gesichtsmodelle (buffalo_l gegen antelopev2) an den benannten Personen (im Immich-ML-Container, dessen Python-venv).
Je Person bis zu 25 Gesichter; jedes Vorschaubild läuft mit beiden Modellen durch Immichs ML-Dienst (Erkennung +
Merkmale), das gefundene Gesicht wird über die Überlappung (IoU >= 0,5) dem gespeicherten Rahmen zugeordnet.
Ausgabe: 1-NN-Treffer, AUC gleich/verschieden, bei maxDistance 0,5 Anteil gleicher Paare darunter und fremder Paare darunter.
Aufruf: python gesichter_test.py <ml-url>"""
import json
import random
import subprocess
import sys
import time
import uuid
import urllib.request
from collections import defaultdict

import numpy as np

URL = sys.argv[1]
MODELLE = ["buffalo_l", "antelopev2"]
SQL = """select p.name, f.id, f."boundingBoxX1", f."boundingBoxY1", f."boundingBoxX2", f."boundingBoxY2",
 f."imageWidth", f."imageHeight", af.path from person p
 join asset_face f on f."personGroupId" = p."personGroupId" and f."deletedAt" is null
 join asset_file af on af."assetId" = f."assetId" and af.type = 'preview'
 where p.name <> ''"""
zeilen = [z.split("|") for z in subprocess.run(["sudo", "-u", "postgres", "psql", "-d", "immich", "-Atc", SQL],
                                                capture_output=True, text=True).stdout.splitlines() if z]
nach_person = defaultdict(list)
for z in zeilen:
    nach_person[z[0]].append(z)
random.seed(19112026)
auswahl = [z for p, fs in nach_person.items() for z in random.sample(fs, min(25, len(fs)))]
print(f"{len(nach_person)} Personen, {len(auswahl)} Gesichter", flush=True)


def anfrage(modell, data):
    b = uuid.uuid4().hex
    entries = {"facial-recognition": {"detection": {"modelName": modell, "options": {"minScore": 0.7}},
                                      "recognition": {"modelName": modell, "options": {}}}}
    body = (f"--{b}\r\nContent-Disposition: form-data; name=\"entries\"\r\n\r\n").encode() + json.dumps(entries).encode() + (
        f"\r\n--{b}\r\nContent-Disposition: form-data; name=\"image\"; filename=\"x.jpg\"\r\n"
        "Content-Type: image/jpeg\r\n\r\n").encode() + data + f"\r\n--{b}--\r\n".encode()
    r = urllib.request.Request(URL + "/predict", data=body, headers={"Content-Type": f"multipart/form-data; boundary={b}"})
    return json.loads(urllib.request.urlopen(r, timeout=600).read())


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)


merkmale = {m: {} for m in MODELLE}
for m in MODELLE:
    t = time.time()
    for name, fid, x1, y1, x2, y2, w, h, pfad in auswahl:
        try:
            r = anfrage(m, open(pfad, "rb").read())
        except Exception as e:
            print("Fehler", m, pfad, e, flush=True)
            continue
        sx, sy = r["imageWidth"] / float(w), r["imageHeight"] / float(h)
        ziel = (float(x1) * sx, float(y1) * sy, float(x2) * sx, float(y2) * sy)
        beste = max(r.get("facial-recognition", []), key=lambda f: iou(ziel, (f["boundingBox"]["x1"], f["boundingBox"]["y1"],
                    f["boundingBox"]["x2"], f["boundingBox"]["y2"])), default=None)
        if beste and iou(ziel, (beste["boundingBox"]["x1"], beste["boundingBox"]["y1"], beste["boundingBox"]["x2"],
                                beste["boundingBox"]["y2"])) >= 0.5:
            e = np.array(json.loads(beste["embedding"]) if isinstance(beste["embedding"], str) else beste["embedding"], np.float32)
            merkmale[m][fid] = (name, e / np.linalg.norm(e))
    print(f"{m}: {len(merkmale[m])} von {len(auswahl)} Gesichtern gefunden in {time.time() - t:.0f} s", flush=True)

if len(sys.argv) > 2:   # Merkmale sichern, um Schwellen ohne neuen Lauf auszuwerten
    np.savez(sys.argv[2], **{f"{m}|{fid}|{n}": e for m in MODELLE for fid, (n, e) in merkmale[m].items()})
gemeinsam = sorted(set(merkmale[MODELLE[0]]) & set(merkmale[MODELLE[1]]))
print(f"in beiden gefunden: {len(gemeinsam)}\n", flush=True)
for m in MODELLE:
    namen = [merkmale[m][f][0] for f in gemeinsam]
    E = np.stack([merkmale[m][f][1] for f in gemeinsam])
    S = E @ E.T
    np.fill_diagonal(S, -9)
    nn = np.argmax(S, 1)
    nn_ok = np.mean([namen[i] == namen[j] for i, j in enumerate(nn)])
    gleich = np.array([[a == b for b in namen] for a in namen])
    iu = np.triu_indices(len(namen), 1)
    sim, lab = S[iu], gleich[iu]
    pos, neg = sim[lab], sim[~lab]
    # AUC: Wahrscheinlichkeit, dass ein gleiches Paar ähnlicher ist als ein fremdes
    rng = np.random.default_rng(0)
    auc = np.mean(rng.choice(pos, 200000) > rng.choice(neg, 200000))
    dist = 1 - sim
    print(f"{m:11} 1-NN gleiche Person {nn_ok:.1%} | AUC {auc:.4f} | bei Abstand < 0,5: gleiche Paare {np.mean(dist[lab] < 0.5):.1%},"
          f" fremde Paare {np.mean(dist[~lab] < 0.5):.2%} | Ähnlichkeit gleich {pos.mean():.3f} fremd {neg.mean():.3f}", flush=True)
    for s in (0.5, 0.55, 0.6, 0.65, 0.7):
        print(f"    Abstand < {s:.2f}: gleiche Paare {np.mean(dist[lab] < s):.1%}, fremde Paare {np.mean(dist[~lab] < s):.3%}"
              f" ({int(np.sum(dist[~lab] < s))} von {int(np.sum(~lab))})", flush=True)
