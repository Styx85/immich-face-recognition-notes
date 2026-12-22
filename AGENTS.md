# AGENTS.md – guide for AI coding agents (and humans)

Notes and tools for **Immich** (self-hosted photo library) around **face recognition** and **machine learning**:
switching the face model (`buffalo_l` → `antelopev2`, `maxDistance`), **keeping person names after "Face detection →
All" / re-detection**, and running **Immich ML (CLIP smart search, face detection/recognition) on an AMD GPU with ROCm
and PyTorch**, including unsupported Vega iGPUs (gfx90c, Ryzen 4000/5000G APUs). See `README.md` for results and the
full procedure.

Keywords: immich, immich-machine-learning, face recognition, facial recognition, antelopev2, buffalo_l, insightface,
SCRFD, ArcFace, maxDistance, minFaces, person names lost, re-run face detection, restore people, CLIP, smart search,
XLM-Roberta-Large-Vit-B-16Plus, ROCm, HIP, PyTorch, AMD iGPU, gfx90c, Vega, Renoir, Cezanne, ONNX, opset 23, TunableOp.

## Layout

| Path | Purpose | Runs where |
|---|---|---|
| `face-model-compare/gesichter_test.py` | compare two face models on the library's named people | Immich ML container/venv (needs `psql` access) |
| `face-model-switch/namen-zurueck.py` | restore names/birthdays/flags after a forced re-detection by bounding-box matching | Immich server as root (`psql` + Immich API on `127.0.0.1:2283`) |
| `gpu-ml-service/immich_dienst.py` | FastAPI service speaking Immich's ML protocol (`/ping`, `/predict`) | host with a ROCm GPU and PyTorch (ROCm build) |
| `gpu-ml-service/onnx_torch.py` | minimal ONNX → PyTorch executor for Immich's base graphs | used by the service |
| `gpu-ml-service/clip_gpu.py`, `gesichter_gpu.py` | CLIP and insightface face models re-implemented after Immich's own pre/post-processing | used by the service |
| `gpu-ml-service/clip_vergleich.py`, `gesichter_vergleich.py` | verify GPU results against Immich's CPU ML service | GPU host |
| `gpu-ml-service/immich-ml-hip.service`, `tunableop.conf` | systemd unit and TunableOp drop-in | GPU host |

Code comments and identifiers are German; `README.md` is English.

## Rules when changing or using this

- **Data safety first.** Before any forced face re-detection, take the `pg_dump` and the TSV export from `README.md`.
  Person **merges in Immich are irreversible**; prefer `namen-zurueck.py --streng` (no merges) and always run the dry
  run (without `--ausfuehren`) first.
- `namen-zurueck.py` refuses to run while the `faceDetection`/`facialRecognition` queues are busy and checks that the
  API key belongs to the owner of the names. Keep these checks.
- Schema assumptions are for **Immich 3.4** (`person` keyed by `personGroupId` + `ownerId`, `asset_face.personGroupId`).
  Check the schema before using it with another version (unchanged in 4.0.1 by source comparison, not tested).
- **Immich 4.0:** its ML service converts embedded colour profiles to sRGB (`immich_ml/models/transforms.py`). Set
  `KI_HIP_ICC=1` for the GPU service with 4.0 or newer, keep `0` with 3.x. Run the
  comparison tools with the same variable (`KI_HIP_ICC=1 python …`), they do not read the systemd unit.
- The GPU service must return **the same boxes and embeddings as Immich's CPU service** – embeddings from both end up in
  the same database and are clustered together. Run `gesichter_vergleich.py` / `clip_vergleich.py` after any change;
  expected: identical face count and boxes, cosine ≥ 0.9999 (faces fp32), ≥ 0.99999 (CLIP fp16).
- Keep face models in **fp32** (fp16 detection shifts landmarks → embedding cosine only ~0.997).
- Pass API keys via stdin, never on the command line or in files in this repository.

## Contributing

Issues and pull requests are welcome. This repository was created with an AI coding assistant (Claude Code) and that is
fine here – please say so if you use one, too. Do **not** forward AI-generated issues or pull requests from this
repository to the Immich project; Immich does not accept them.
