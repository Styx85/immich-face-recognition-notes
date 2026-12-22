# Immich face recognition & ML on an AMD iGPU – notes from live operation

Findings, measurements and scripts from running [Immich](https://immich.app) 3.4 on a home server (~48,000 photos):

1. **Switching the face recognition model to `antelopev2`** – measured against `buffalo_l`, with a recommended `maxDistance`.
2. **Keeping your named people when you re-run face detection** – Immich deletes them; a script restores the names.
3. **Running Immich's machine learning (CLIP smart search + face recognition) on an unsupported AMD iGPU** (Vega,
   gfx90c) through PyTorch/ROCm, with GPU + CPU working in parallel.

> **Why this is a separate repository:** Immich does not accept AI-assisted contributions (see their
> [CONTRIBUTING.md](https://github.com/immich-app/immich/blob/main/CONTRIBUTING.md)). The work here was done with an AI
> coding assistant (Claude Code) on my own server, so instead of a pull request: here are my findings and optimisations
> from live operation, free to use. Everything was measured on one installation – check it against yours.

Tested with Immich 3.4.1 (server and machine-learning), PostgreSQL with VectorChord, AMD Ryzen 5 5600G (Vega 7 iGPU,
gfx90c), ROCm 10.1 (TheRock) with [gfx90c patches](https://github.com/Styx85/gfx90c-rocm), PyTorch 2.15 (ROCm).
Code comments are in German.

> **Immich 4.0 (released 18 Dec 2026):** not tested here yet. From comparing the source of 3.4.1 and 4.0.1:
> - The ML protocol and the database tables used here are unchanged, and the API calls of `namen-zurueck.py` still exist.
>   "Face detection → All" still deletes named people, so section 2 still applies.
> - **GPU service (section 3): set `KI_HIP_ICC=1` with Immich 4.0 or newer.** Immich's own ML service now converts images
>   with an embedded colour profile (e.g. Display P3) to sRGB first. With the switch on, the decoded pixels are identical
>   to Immich 4.0.1's code; off (default) they match 3.x. Without it, embeddings can differ from the CPU service.

---

## 1. `antelopev2` vs. `buffalo_l` (face recognition model)

`face-model-compare/gesichter_test.py` takes up to 25 faces of every **named** person in your library, runs each
preview through Immich's own ML service with both models (detection + embedding), matches the detected face to the
stored box (IoU ≥ 0.5) and compares same-person and different-person pairs.

Result on 18 named people (423 faces, 84,332 different-person pairs):

| Model | same-person pairs below the distance | different-person pairs below the distance |
|---|---|---|
| `buffalo_l` (Immich default), `maxDistance` 0.5 | 61 % | – |
| `antelopev2`, `maxDistance` 0.5 | **71 %** | **0** |
| `antelopev2`, `maxDistance` 0.55 | **82 %** | 3 of 84,332 |

So `antelopev2` separates people clearly better, and relaxing `maxDistance` slightly to **0.55** groups many more faces
of the same person at almost no cost. Going further gets expensive quickly (each 0.05 step adds noticeably more
different-person pairs), so measure on your own library before going higher.

After switching (full re-detection of 47,795 photos): 44,546 faces (42,206 before), 36,056 of them in 2,196 people,
8,490 left unassigned (fewer than `minFaces` = 3 similar faces). Most named people ended up with more faces than before
(0–39 %, typically 10–15 %): photos of the same person that `buffalo_l` had not grouped.

## 2. Keep named people when re-running face detection

**Problem:** "Face detection → All" (`PUT /api/jobs/faceDetection {"command":"start","force":true}`) deletes all
machine-learning faces and then every person without faces – **including all named people**. Changing the model
requires exactly this, so a model switch silently drops all your names (and birthdays, favourites, hidden flags).

**Procedure** (details in `face-model-switch/namen-zurueck.py`):

1. **Back up** (on the Immich server, e.g. `pg_dump -Fc -t person -t person_group -t person_user -t asset_face -t
   face_search -t system_metadata immich`) and export a TSV of every named face (column names as in Immich 3.4):

   ```bash
   sudo -u postgres psql -d immich -A -F $'\t' -P footer=off -c 'select p."personGroupId", p."ownerId", p.name,
     p."birthDate", p."isHidden", p."isFavorite", p.color, f."assetId", f."boundingBoxX1", f."boundingBoxY1",
     f."boundingBoxX2", f."boundingBoxY2", f."imageWidth", f."imageHeight", f."sourceType", f."ownerId"
     from person p join asset_face f on f."personGroupId" = p."personGroupId" and f."ownerId" = p."ownerId"
     and f."deletedAt" is null where p.name <> $$$$' > namen-gesichter.tsv
   ```

   (Unaligned output with a header line; NULL becomes an empty field, which the script expects.)
2. Set the new model and `maxDistance` (`system_metadata.system-config` → `machineLearning.facialRecognition`, or via
   the API/UI), restart Immich.
3. Start face detection with `force`. Wait until both the `faceDetection` and `facialRecognition` queues are empty
   (clustering runs single-threaded, but was fast here: ~37,000 jobs in ~20 min).
4. Dry run: `python3 namen-zurueck.py namen-gesichter.tsv --streng` – prints, per name, which new person would get the
   name and why other candidates were skipped. Nothing is changed.
5. Apply: `python3 namen-zurueck.py namen-gesichter.tsv --streng --ausfuehren` (owner's API key on stdin).

**How the matching works:** every old named face is matched to a new face on the same photo by bounding-box overlap
(IoU ≥ 0.5, one-to-one, highest overlap first). Per name, the new person with the most matches gets the name if it is
not already named differently and enough of its faces are known faces of that name.

- `--streng` (strict, recommended): a name is only set if the new person contains **no** face that carried a different
  name before, and **no** persons are merged. Everything else stays unnamed – easy to fix by hand, while merges in
  Immich cannot be undone.
- Without `--streng`: up to 5 % faces of other names are tolerated and clean, mostly-known groups are merged into the
  main person.

Result here: 10,337 named faces, 18 names; practically all old faces were found again; **16 of 18 names restored
automatically**. The two remaining cases were (a) siblings, where 20 faces previously named as the sister ended up in
the brother's new cluster, and (b) a person whose new cluster also contained a former unnamed cluster of the same person
(the old model had split her). Both were left unnamed on purpose and fixed by hand.

## 3. Immich ML on an unsupported AMD iGPU (ROCm via PyTorch)

Immich's GPU options (ONNX Runtime with ROCm/MIGraphX, OpenVINO, CUDA, …) don't cover older AMD iGPUs like the Vega in
Ryzen 4000/5000G APUs. `gpu-ml-service/` is a small FastAPI service that speaks Immich's ML protocol (`/ping`,
`/predict`) and runs the heavy models on the GPU with PyTorch (ROCm build), forwarding everything else to Immich's
regular CPU ML container.

- **`onnx_torch.py`** – a minimal ONNX executor on PyTorch for Immich's own base graphs (`model.onnx` +
  `model.safetensors`, opset 19/23; onnx2torch can't read opset 23). Implements only the operators these models use.
- **`clip_gpu.py`** – CLIP smart search (tested with `XLM-Roberta-Large-Vit-B-16Plus`), Immich's pre-processing
  re-implemented, fp16, batched (up to 8 images per GPU run).
- **`gesichter_gpu.py`** – face detection (SCRFD) + recognition (ArcFace ResNet100) for insightface models like
  `antelopev2`; letterbox, SCRFD decoding, NMS and Umeyama alignment copied from Immich so boxes and embeddings match.
- **`immich_dienst.py`** – the service: CLIP and faces on the GPU, the rest (OCR, unknown models) forwarded. If more
  than `KI_HIP_GESICHT_MAX` (2) face requests are open, further ones go to the CPU service, so **GPU and CPU work in
  parallel**. A hung GPU call (> 60 s) makes `/ping` return 503 and requests go to the CPU. After
  `KI_HIP_LEERLAUF` seconds without a request (default 600, 0 = never) the models are unloaded, because an iGPU shares the
  host's RAM; the next request loads them again (4 to 11 s here).

Configure Immich with two ML URLs, GPU service first, CPU service second (fallback), e.g. `machineLearning.urls =
["http://gpu-host:3003", "http://immich-machine-learning:3003"]`, and raise `job.faceDetection.concurrency` /
`job.smartSearch.concurrency` to 4.

**Measured (Vega 7, 7 CUs):**

| | CPU (Immich ML, 6 cores) | GPU service |
|---|---|---|
| CLIP image, end-to-end | 259 ms | **127 ms** (fp16; cosine to CPU ≥ 0.999997) |
| CLIP, whole library (~50,000 photos) | ≈ 6 h | **≈ 70 min** (16.1 images/s with 8 parallel requests) |
| Faces, re-detection throughput | 5.0 images/s | **10.4 images/s** (GPU + CPU overflow, ~55 % on the GPU) |
| Faces per image (avg. 2.6 faces) | – | 306 ms (fp32) |

Face accuracy vs. Immich's CPU service on 60 photos: 154/154 faces, identical boxes (0 px), embedding cosine ≥ 0.99998
in fp32. **Use fp32 for faces:** fp16 detection shifts landmarks slightly, which changes the alignment and drops the
embedding cosine to 0.9966, for only 15 % speed.

**Pitfalls found on gfx90c (MIOpen/rocBLAS):**

- `torch.backends.cudnn.benchmark = True` (MIOpen find mode) crashes with "device kernel image is invalid"; the default
  convolution path works.
- MIOpen picked kernels without gfx90c code for the ViT patch embedding depending on batch size → that convolution is
  done as tiles + matmul (rocBLAS) in `onnx_torch.py`.
- im2col + rocBLAS instead of MIOpen for the face models brought nothing (fp32 same speed).
- **PyTorch TunableOp** helps other models on this GPU (Whisper −20 %), see `tunableop.conf` (systemd drop-in; write
  `%%d` in unit files). It has no effect on CLIP/faces here because they had no tuned entries.

Model files: copy Immich's cached models (`/cache/clip/<model>/v2/` and `/cache/facial-recognition/<model>/v2/`)
without the `cpu/` sub-folders. Immich 4.0 uses the `v2` files by default, 3.4.1 used `main` unless configured; the GPU and
the CPU service must use the same revision. The service also needs `opencv-python-headless` in the same version as Immich (for
identical resizing/alignment), `fastapi`, `uvicorn`, `httpx`, `python-multipart`, `orjson`, `onnx`, `tokenizers`.
Comparison tools: `clip_vergleich.py`, `gesichter_vergleich.py` (GPU vs. CPU service on your own photos).

## Files

| Path | What |
|---|---|
| `face-model-compare/gesichter_test.py` | compare face models on your named people (run in Immich's ML venv) |
| `face-model-switch/namen-zurueck.py` | restore names after a forced re-detection (dry run / `--ausfuehren`, `--streng`) |
| `gpu-ml-service/` | Immich-compatible ML service on ROCm (CLIP + faces), systemd unit, comparison tools |

## License

Code: MIT. Text: CC BY 4.0. Immich is a trademark of its respective owners; this project is not affiliated with Immich.
