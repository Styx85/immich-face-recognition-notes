"""Immich-kompatibler ML-Dienst auf einer AMD-GPU (ROCm/HIP über PyTorch): CLIP (Smart Search) und Gesichtserkennung auf
der GPU, alles andere (OCR, unbekannte Modelle) wird an Immichs eigenen ML-Dienst (CPU) weitergereicht.

Immich spricht ihn wie immich-machine-learning an (GET /, GET /ping, POST /predict mit multipart "entries" +
"image"|"text"). In Immich steht er als erste ML-Adresse, der CPU-Dienst als zweite (Rückfall).

Robustheit: GPU-Aufrufe laufen in einem eigenen Thread (ein Lauf zur Zeit), Weiterleitungen in einem getrennten Pool –
eine hängende GPU blockiert also nie die Weiterleitung. Hängt ein GPU-Aufruf länger als HAENGT_NACH, gehen auch
CLIP-Anfragen direkt an den CPU-Dienst und /ping meldet 503. Scheitert Laden/Aufwärmen eines Modells, startet der
Dienst trotzdem und reicht dessen Anfragen weiter.

Gesichter: ist mehr als KI_HIP_GESICHT_MAX Gesichter-Anfragen gleichzeitig offen, gehen weitere an den CPU-Dienst –
GPU und CPU arbeiten dann parallel (beide liefern dieselben Rahmen und Merkmale, siehe gesichter_vergleich.py).

Umgebung: KI_HIP_MODELLE (Ordner mit Immich-Modellordnern, je config.json/textual/visual),
          KI_HIP_GESICHTER (Ordner mit Gesichtsmodellen, je detection/ und recognition/model.onnx),
          KI_HIP_GESICHT_DET_FP16, KI_HIP_GESICHT_REC_FP16 (1 = fp16; Standard 0 = fp32, exakt wie die CPU),
          KI_HIP_GESICHT_MAX (Standard 2, 0 = nie an die CPU abgeben),
          KI_HIP_WEITER (URL des CPU-Dienstes), KI_HIP_FP16 (1 = fp16 für CLIP, Standard), KI_HIP_GERAET (cuda),
          KI_HIP_ICC (1 = Farbprofile nach sRGB umrechnen wie Immich ab 4.0; Standard 0 = wie Immich 3.x),
          KI_HIP_LEERLAUF (s, Standard 600; 0 = nie entladen).

Speicher: Eine iGPU nutzt den Arbeitsspeicher des Hosts mit. CLIP und Gesichter werden deshalb nach KI_HIP_LEERLAUF ohne
Anfrage entladen (neu laden: 4 bis 11 s beim nächsten Bild) und der PyTorch-Zwischenspeicher freigegeben.
"""
from __future__ import annotations

import asyncio
import gc
import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path

import httpx
import numpy as np
import torch
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from PIL import Image

from clip_gpu import ClipModell, decode, serialize
from gesichter_gpu import GesichtModell, antwort as gesicht_antwort

MODELLE = Path(os.environ.get("KI_HIP_MODELLE", "/srv/ki-hip/modelle"))
WEITER = os.environ.get("KI_HIP_WEITER", "http://immich-machine-learning:3003").rstrip("/")
DTYPE = torch.float16 if os.environ.get("KI_HIP_FP16", "1") == "1" else torch.float32
GERAET = os.environ.get("KI_HIP_GERAET", "cuda")
GESICHTER = Path(os.environ.get("KI_HIP_GESICHTER", "/srv/ki-hip/gesichter"))
GESICHT_DET = torch.float16 if os.environ.get("KI_HIP_GESICHT_DET_FP16", "0") == "1" else torch.float32
GESICHT_REC = torch.float16 if os.environ.get("KI_HIP_GESICHT_REC_FP16", "0") == "1" else torch.float32
GESICHT_MAX = int(os.environ.get("KI_HIP_GESICHT_MAX", "2"))
HAENGT_NACH = 60.0  # s: so lange darf ein GPU-Aufruf dauern, bevor er als hängend gilt
LEERLAUF = float(os.environ.get("KI_HIP_LEERLAUF", "600"))

log = logging.getLogger("ki-hip")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
app = FastAPI()
_modelle: dict[str, ClipModell] = {}
_kaputt: dict[str, str] = {}          # Modell → Fehler beim Laden (wird weitergereicht)
_laden = threading.Lock()
_laeufe: dict[int, float] = {}        # laufende GPU-Aufrufe: id → Startzeit
_laeufe_lock = threading.Lock()
_zaehler = {"gpu": 0, "weiter": 0, "fehler": 0, "haengt_weiter": 0, "gesichter_gpu": 0, "gesichter_cpu": 0}
_gesicht_modelle: dict[str, GesichtModell] = {}
_gesicht_kaputt: dict[str, str] = {}
_gesichter_offen = 0                  # Gesichter-Anfragen, die gerade die GPU nutzen (nur im Event-Loop geändert)
_letzte_bildanfrage = time.time()     # Ende der letzten CLIP-/Gesichter-Anfrage (Entladen nach Leerlauf)
_bilder_offen = 0                     # laufende CLIP-/Gesichter-Anfragen (nur im Event-Loop geändert)
_ladefehler: dict[str, float] = {}    # Modell → Zeitpunkt des letzten gescheiterten Ladens
_reste = False                        # gescheitertes Laden: Zwischenspeicher noch freizugeben
LADE_PAUSE = 60.0  # s: nach einem Ladefehler gehen Anfragen so lange direkt an den CPU-Dienst
_gpu_pool = ThreadPoolExecutor(1, thread_name_prefix="gpu")      # eine GPU, ein Lauf zur Zeit
_weiter_pool = ThreadPoolExecutor(8, thread_name_prefix="weiter")
_client = httpx.Client(timeout=httpx.Timeout(600.0, connect=5.0))


def _haengt() -> bool:
    jetzt = time.time()
    with _laeufe_lock:
        return any(jetzt - t > HAENGT_NACH for t in _laeufe.values())


def _lade(name: str, erzeugen):
    """Modell laden; scheitert es (z. B. zu wenig Speicher), nicht bei jeder Anfrage neu versuchen."""
    global _reste
    try:
        m = erzeugen()
    except Exception:
        _ladefehler[name], _reste = time.time(), True
        raise
    _ladefehler.pop(name, None)
    return m


def _lade_pause(name: str) -> bool:
    return time.time() - _ladefehler.get(name, float("-inf")) < LADE_PAUSE


def _modell(name: str) -> ClipModell | None:
    if name in _kaputt or not (MODELLE / name / "config.json").exists():
        return None
    with _laden:
        if name not in _modelle:
            if _lade_pause(name):
                return None
            t = time.time()
            _modelle[name] = _lade(name, lambda: ClipModell(MODELLE / name, GERAET, DTYPE))
            log.info("Modell %s geladen in %.1f s (%s)", name, time.time() - t, DTYPE)
        return _modelle[name]


def _gesicht_bereit(name) -> bool:
    if not isinstance(name, str):
        return False
    d = GESICHTER / name
    return (name not in _gesicht_kaputt and "/" not in name and name not in ("", ".", "..")
            and (d / "detection" / "model.onnx").exists() and (d / "recognition" / "model.onnx").exists())


def _gesicht_modell(name: str) -> GesichtModell | None:
    if not _gesicht_bereit(name):
        return None
    with _laden:
        if name not in _gesicht_modelle:
            if _lade_pause(name):
                return None
            t = time.time()
            _gesicht_modelle[name] = _lade(name, lambda: GesichtModell(GESICHTER / name, GERAET, GESICHT_DET, GESICHT_REC))
            log.info("Gesichtsmodell %s geladen in %.1f s (Erkennung %s, Merkmale %s)", name, time.time() - t,
                     GESICHT_DET, GESICHT_REC)
        return _gesicht_modelle[name]


def _gpu(fn, *args):
    """Läuft im GPU-Thread; die Startzeit zählt ab dem tatsächlichen Beginn (nicht ab dem Warten)."""
    key = threading.get_ident() ^ id(args)
    with _laeufe_lock:
        _laeufe[key] = time.time()
    try:
        return fn(*args)
    finally:
        with _laeufe_lock:
            _laeufe.pop(key, None)


_vor_pool = ThreadPoolExecutor(4, thread_name_prefix="vorber")   # Bild dekodieren/skalieren parallel zur GPU
BATCH_MAX = 8
_bild_queue: asyncio.Queue | None = None


def _vorbereiten(m: ClipModell, data: bytes):
    img = decode(data)
    return m.vorbereiten(img), img.height, img.width


async def _bündler() -> None:
    """Nimmt alle wartenden Bilder (bis BATCH_MAX) und rechnet sie in einem GPU-Lauf; was während des Laufs ankommt,
    bildet das nächste Bündel (kein künstliches Warten)."""
    loop = asyncio.get_running_loop()
    while True:
        gruppe = [await _bild_queue.get()]
        while len(gruppe) < BATCH_MAX:
            try:
                gruppe.append(_bild_queue.get_nowait())
            except asyncio.QueueEmpty:
                break
        nach_modell: dict[str, list] = {}
        for eintrag in gruppe:
            nach_modell.setdefault(eintrag[0], []).append(eintrag)
        for name, eintraege in nach_modell.items():
            try:
                vecs = await loop.run_in_executor(_gpu_pool, _gpu, eintraege[0][3].bilder, [e[1] for e in eintraege])
                for e, v in zip(eintraege, vecs):
                    if not e[2].done():
                        e[2].set_result(v)
                _zaehler["buendel"] = _zaehler.get("buendel", 0) + 1
            except Exception as ex:
                for e in eintraege:
                    if not e[2].done():
                        e[2].set_exception(ex)
        # Das Warten auf das nächste Bild hält sonst das letzte Bündel (samt Modell) am Leben – entladen hieße nicht frei
        gruppe = nach_modell = eintraege = eintrag = e = None


_bündler_task: asyncio.Task | None = None


def _bündler_ende(task: asyncio.Task) -> None:
    """Endet der Bündler unerwartet, würden alle Bild-Anfragen ewig warten: protokollieren und neu starten."""
    global _bündler_task
    if task.cancelled():
        return
    log.error("Bündler beendet (%r) – starte neu", task.exception())
    _bündler_task = asyncio.get_running_loop().create_task(_bündler())
    _bündler_task.add_done_callback(_bündler_ende)


@app.on_event("startup")
async def _bündler_starten() -> None:
    global _bild_queue, _bündler_task
    _bild_queue = asyncio.Queue()
    _bündler_task = asyncio.get_running_loop().create_task(_bündler())
    _bündler_task.add_done_callback(_bündler_ende)


@app.on_event("startup")
def _vorladen() -> None:
    puffer = BytesIO()
    Image.new("RGB", (320, 240), (128, 128, 128)).save(puffer, format="JPEG")
    for d in sorted(MODELLE.iterdir()) if MODELLE.exists() else []:
        if not (d / "config.json").exists():
            continue
        try:
            m = _modell(d.name)
            _gpu(m.text, "aufwärmen")
            for _ in range(2):   # erste Faltung/Attention-Kernel kosten sonst ~4 s bei der ersten Anfrage
                _gpu(m.bild, puffer.getvalue())
        except Exception as e:
            _kaputt[d.name] = repr(e)
            _modelle.pop(d.name, None)
            log.exception("Modell %s nicht nutzbar – seine Anfragen gehen an den CPU-Dienst", d.name)


@app.on_event("startup")
def _gesichter_vorladen() -> None:
    puffer = BytesIO()
    Image.new("RGB", (640, 480), (128, 128, 128)).save(puffer, format="JPEG")
    for d in sorted(GESICHTER.iterdir()) if GESICHTER.exists() else []:
        if not _gesicht_bereit(d.name):
            continue
        try:
            m = _gesicht_modell(d.name)
            leer = np.full((480, 640, 3), 128, np.uint8)
            for _ in range(2):   # Erkennung und Merkmale je einmal durch MIOpen (Kernel-Auswahl/-Cache)
                _gpu(m.erkennen, [m.vorbereiten(leer)[0]])
                _gpu(m.merkmale, np.zeros((1, 112, 112, 3), np.uint8))
        except Exception as e:
            _gesicht_kaputt[d.name] = repr(e)
            _gesicht_modelle.pop(d.name, None)
            log.exception("Gesichtsmodell %s nicht nutzbar – seine Anfragen gehen an den CPU-Dienst", d.name)


# --- Speicher freigeben nach Leerlauf ----------------------------------------------------------------------------

def _ruht() -> bool:
    return bool(LEERLAUF > 0 and _bilder_offen == 0 and time.time() - _letzte_bildanfrage >= LEERLAUF
                and (_modelle or _gesicht_modelle))


def _speicher_frei() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


async def _waechter() -> None:
    global _reste
    loop = asyncio.get_running_loop()
    while True:
        await asyncio.sleep(min(60.0, LEERLAUF))
        if _reste and not _haengt():   # hier statt im except: dort hält der Traceback die Tensoren noch fest
            _reste = False
            try:
                await loop.run_in_executor(_gpu_pool, _speicher_frei)
            except Exception:
                log.exception("Freigeben nach Ladefehler fehlgeschlagen")
        if not _ruht() or _haengt():
            continue
        # Prüfen und Leeren ohne await dazwischen: Anfragen zählen sich im selben Event-Loop an und ab
        entladen = list(_modelle) + list(_gesicht_modelle)
        _modelle.clear()
        _gesicht_modelle.clear()
        try:
            await loop.run_in_executor(_gpu_pool, _speicher_frei)
        except Exception:
            log.exception("Aufräumen nach Leerlauf fehlgeschlagen")
        _zaehler["entladen"] = _zaehler.get("entladen", 0) + 1
        log.info("Leerlauf: entladen %s", ", ".join(entladen))


_waechter_task: asyncio.Task | None = None


@app.on_event("startup")
async def _waechter_starten() -> None:
    global _letzte_bildanfrage, _waechter_task
    _letzte_bildanfrage = time.time()   # Vorladen zählt nicht als Leerlauf
    if LEERLAUF > 0:
        _waechter_task = asyncio.get_running_loop().create_task(_waechter())


@app.get("/")
def root() -> JSONResponse:
    return JSONResponse({"message": "Immich ML"})


@app.get("/ping")
def ping() -> Response:
    if _haengt():
        return PlainTextResponse("GPU hängt", status_code=503)
    return PlainTextResponse("pong")


@app.get("/status")
def status() -> JSONResponse:
    return JSONResponse({"modelle": list(_modelle), "kaputt": _kaputt, "dtype": str(DTYPE), "haengt": _haengt(),
                         "gesichter": list(_gesicht_modelle), "gesichter_kaputt": _gesicht_kaputt,
                         "gesichter_offen": _gesichter_offen, "gesicht_max": GESICHT_MAX,
                         "zaehler": _zaehler, "weiter": WEITER, "leerlauf_s": LEERLAUF})


def _lokal(entries: dict) -> tuple[str, str] | None:
    """(modellname, 'visual'|'textual'), wenn die Anfrage nur CLIP für ein lokal nutzbares Modell will."""
    if set(entries) != {"clip"} or not isinstance(entries["clip"], dict) or len(entries["clip"]) != 1:
        return None
    art, opt = next(iter(entries["clip"].items()))
    if art not in ("visual", "textual") or not isinstance(opt, dict):
        return None
    name = opt.get("modelName", "")
    if name in _kaputt or not (MODELLE / name / "config.json").exists():
        return None
    return name, art


def _lokal_gesicht(entries: dict) -> tuple[str, float] | None:
    """(modellname, minScore), wenn die Anfrage nur Gesichtserkennung (Erkennung + Merkmale, gleiches Modell) will."""
    if set(entries) != {"facial-recognition"} or not isinstance(entries["facial-recognition"], dict):
        return None
    fr = entries["facial-recognition"]
    if set(fr) != {"detection", "recognition"} or not all(isinstance(v, dict) for v in fr.values()):
        return None
    name = fr["detection"].get("modelName", "")
    if fr["recognition"].get("modelName") != name or not _gesicht_bereit(name):
        return None
    try:
        return name, float((fr["detection"].get("options") or {}).get("minScore", 0.7))
    except (TypeError, ValueError):
        return None


def _gesicht_vorbereiten(m: GesichtModell, data: bytes):
    rgb = np.asarray(decode(data), dtype=np.uint8)
    if rgb.shape[0] == 0 or rgb.shape[1] == 0:
        return rgb, None, 0.0
    canvas, scale = m.vorbereiten(rgb)
    return rgb, canvas, scale


class _GpuHaengt(Exception):
    pass


async def _gesichter(request: Request, body: bytes, form, name: str, min_score: float) -> Response:
    global _gesichter_offen
    if _haengt():
        _zaehler["haengt_weiter"] += 1
        return await _weiterreichen(request, body)
    if GESICHT_MAX and _gesichter_offen >= GESICHT_MAX:
        _zaehler["gesichter_cpu"] += 1
        return await _weiterreichen(request, body)
    datei = form.get("image")
    if datei is None:
        return JSONResponse({"detail": "Either image or text must be provided"}, status_code=400)
    _gesichter_offen += 1
    loop = asyncio.get_running_loop()

    async def gpu(fn, *args):
        # vor jedem GPU-Schritt: hängt die GPU, nicht hinter dem Hänger im GPU-Thread anstellen
        if _haengt():
            raise _GpuHaengt
        return await loop.run_in_executor(_gpu_pool, _gpu, fn, *args)

    try:
        m = _gesicht_modelle.get(name) or await loop.run_in_executor(_gpu_pool, _gpu, _gesicht_modell, name)
        if m is None:
            raise _GpuHaengt   # nicht ladbar → CPU-Dienst
        data = await datei.read()
        rgb, canvas, scale = await loop.run_in_executor(_vor_pool, _gesicht_vorbereiten, m, data)
        if canvas is None:
            return JSONResponse({"detail": "Image has zero width or height"}, status_code=400)
        heads = (await gpu(m.erkennen, [canvas]))[0]
        faces = await loop.run_in_executor(_vor_pool, m.auswerten, heads, scale, min_score)
        ergebnis: list = []
        if len(faces["boxes"]):
            crops = await loop.run_in_executor(_vor_pool, m.ausrichten, rgb, faces["landmarks"])
            merkmale = await gpu(m.merkmale, crops)
            ergebnis = await loop.run_in_executor(_vor_pool, gesicht_antwort, faces, merkmale)
        _zaehler["gesichter_gpu"] += 1
        return JSONResponse({"facial-recognition": ergebnis, "imageHeight": rgb.shape[0], "imageWidth": rgb.shape[1]})
    except _GpuHaengt:
        _zaehler["haengt_weiter"] += 1
    except Exception:
        _zaehler["fehler"] += 1
        log.exception("GPU-Fehler bei Gesichtern (%s) – reiche an den CPU-Dienst weiter", name)
    finally:
        _gesichter_offen -= 1
    return await _weiterreichen(request, body)   # nach dem finally: belegt beim Weiterreichen keinen GPU-Platz


async def _weiterreichen(request: Request, body: bytes) -> Response:
    headers = {"content-type": request.headers.get("content-type", "")}
    loop = asyncio.get_running_loop()
    try:
        r = await loop.run_in_executor(_weiter_pool, lambda: _client.post(WEITER + "/predict", content=body, headers=headers))
    except httpx.HTTPError as e:
        _zaehler["fehler"] += 1
        log.error("CPU-Dienst %s nicht erreichbar: %r", WEITER, e)
        return JSONResponse({"detail": f"upstream ML service unreachable: {e!r}"}, status_code=502)
    _zaehler["weiter"] += 1
    return Response(content=r.content, status_code=r.status_code, media_type=r.headers.get("content-type"))


@app.post("/predict")
async def predict(request: Request) -> Response:
    global _bilder_offen, _letzte_bildanfrage
    body = await request.body()
    form = await request.form()
    try:
        try:
            entries = json.loads(form.get("entries") or "{}")
        except json.JSONDecodeError:
            return JSONResponse({"detail": "Invalid request format."}, status_code=422)
        ziel = _lokal(entries)
        gesicht = _lokal_gesicht(entries) if ziel is None else None
        if ziel is None and gesicht is None:
            return await _weiterreichen(request, body)
        _bilder_offen += 1   # solange eine CLIP-/Gesichter-Anfrage läuft, wird nichts entladen
        try:
            if gesicht is not None:
                return await _gesichter(request, body, form, *gesicht)
            return await _clip(request, body, form, *ziel)
        finally:
            _bilder_offen -= 1
            _letzte_bildanfrage = time.time()
    finally:
        await form.close()


async def _clip(request: Request, body: bytes, form, name: str, art: str) -> Response:
    if _haengt():
        _zaehler["haengt_weiter"] += 1
        return await _weiterreichen(request, body)
    loop = asyncio.get_running_loop()
    try:
        m = await loop.run_in_executor(_gpu_pool, _gpu, _modell, name)
        if m is None:
            return await _weiterreichen(request, body)
        if art == "visual":
            datei = form.get("image")
            if datei is None:
                return JSONResponse({"detail": "Either image or text must be provided"}, status_code=400)
            data = await datei.read()
            rgb, h, w = await loop.run_in_executor(_vor_pool, _vorbereiten, m, data)
            fertig = loop.create_future()
            await _bild_queue.put((name, rgb, fertig, m))
            vec = await fertig
            antwort = {"clip": serialize(vec), "imageHeight": h, "imageWidth": w}
        else:
            text = form.get("text")
            if text is None:
                return JSONResponse({"detail": "Either image or text must be provided"}, status_code=400)
            vec = await loop.run_in_executor(_gpu_pool, _gpu, m.text, str(text))
            antwort = {"clip": serialize(vec)}
        _zaehler["gpu"] += 1
        return JSONResponse(antwort)
    except Exception:
        _zaehler["fehler"] += 1
        log.exception("GPU-Fehler bei %s/%s – reiche an den CPU-Dienst weiter", name, art)
        return await _weiterreichen(request, body)
