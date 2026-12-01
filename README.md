# Edge buffet analytics: multi-camera detection, tracking and event logic on NVIDIA Jetson

**The computer-vision core of a smart-buffet system in daily production. A batched YOLO11m TensorRT detector feeds multi-process tracking workers with a custom anchor tracker for static objects, DINOv3 tray embeddings and rule engines that turn tracks into consumption, pass-out and kiosk events. 16 cameras at about 15 FPS on one Jetson AGX Thor.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Jetson](https://img.shields.io/badge/NVIDIA-Jetson%20AGX%20Thor%20%7C%20Orin%20Nano-76B900?logo=nvidia&logoColor=white)
![TensorRT](https://img.shields.io/badge/TensorRT-FP16%20batched-76B900)
![OpenVINO](https://img.shields.io/badge/OpenVINO-kiosk-0071C5)
![License](https://img.shields.io/badge/license-MIT-green)

![Vision pipeline](docs/images/01-pipeline-maestro.jpg)

---

## At a glance

**The problem.** A hotel buffet loses money on food that is put out and never eaten. To measure that automatically, cameras over the buffet, the kitchen pass and a weighing kiosk have to:
- know which tray is which, all day, while people reach in and staff swap trays
- detect when someone takes food (a tong or hand touching a tray)
- record every tray leaving and coming back to the kitchen with its weight and a photo
- run on site, on embedded GPUs, with unreliable networks

**What is in this repo** (the AI/CV parts of the edge system; the platform backend and frontends are not included):

| Part | What it does |
|---|---|
| `edge/shared/inference/` | **Inference coordinator.** The main process grabs one frame per camera, stacks them into one batch, runs **one** YOLO pass for all cameras, and distributes results to worker processes, sidestepping Python's GIL. |
| `edge/shared/detection/` | YOLO wrapper (Ultralytics, TensorRT engine on Jetson) and a batched detection worker. |
| `edge/shared/tracking/anchor_tracker.py` | **AnchorTracker** (2.1k lines): a drop-in replacement for ByteTrack for quasi-static objects (trays, dispensers, bottles). No Kalman filter; EMA-smoothed anchors; spatial (IoU + centre distance) + visual (DINOv3 cosine) matching; long memory with TENTATIVE → CONFIRMED → DORMANT; tolerant confirmation (hits in a window, not consecutive). |
| `edge/shared/tracking/centroid_tracker.py` | Distance-based association for small, fast objects where IoU fails. |
| `edge/shared/embedding/` | DINOv3 ViT-S/16 embedding (384-d CLS) for tray identity and dish identification. |
| `edge/usecases/consumption_counter/` | Tray manager, item groups (individual desserts), **interaction manager** (tong/hand touching a tray → consumption event, with voting over frames), bottle-pour analyser, background identification/refresh workers. |
| `edge/usecases/passout/` | Kitchen pass state machine: one physical tray = one event. Scale streaming + print-block detection (`scale_worker.py`), vision stability gating, kitchen-out / kitchen-in. |
| `kiosk/` | Weighing kiosk: **gating state machine** IDLE → WEIGHING → STABILIZING → CAPTURED driven by scale + vision stability, auto-tare and drift-tare, an OpenVINO detector and DINOv3 embedder, and speculative embedding during the settle delay. |

**Key numbers:**

| | |
|---|---|
| Detector | YOLO11m, 9 classes (bottle, dish, dispenser, guest, item, tong, touch, tray, worker), imgsz 448, 300 epochs: **P 0.926, R 0.931, mAP50 0.947, mAP50-95 0.773** (validation) |
| Kiosk detector | YOLO26n, 320 px, ONNX → OpenVINO |
| Throughput | **16 cameras @ ~15 FPS** on Jetson AGX Thor (TensorRT FP16, batch = N), 3 cameras on Jetson Orin Nano |
| Embedding parity | edge vs offline lab: median cosine 0.995 |

**Role.** Designed and built as project lead at DPI Systems (MBO smart-buffet platform). Weights, camera configurations and the backend client are not published.

---

## How it works

```mermaid
flowchart LR
  subgraph MAIN["Main process (owns the GPU)"]
    C1[cam 0..N<br/>RTSP H.264] --> D[NVDEC decode<br/>letterbox]
    D --> B[Stack into one batch]
    B --> Y[YOLO11m TensorRT FP16<br/>one inference for all cameras]
  end
  Y --> Q{{per-camera queues}}
  subgraph W["Worker processes (x3)"]
    Q --> T[AnchorTracker<br/>trays / dispensers / bottles]
    Q --> BT[ByteTrack<br/>people]
    T --> E[DINOv3 embeddings<br/>tray identity]
    T --> R[Use-case rules<br/>touch voting, item groups,<br/>pass-out state machine]
    BT --> R
  end
  R --> EV[Events: consumption, exposed,<br/>kitchen out/in, people count]
  EV --> S[(Event sink<br/>de-dup 5 s)]
```

![Production machine](docs/images/edge-03-machine.jpg)

### AnchorTracker: why not ByteTrack for trays
ByteTrack assumes objects move and that a lost track is gone. Buffet trays sit still for hours, are hidden by people for seconds, and get swapped by staff.

| Problem | AnchorTracker answer |
|---|---|
| Hands occlude a tray for many frames | **DORMANT** state keeps the anchor in memory and re-attaches it when it reappears |
| Detector flickers on a static object | confirmation counts hits *within a window*, not consecutive hits |
| Kalman prediction drifts for static objects | no motion model: an EMA-smoothed anchor plus a stable *home* box |
| Two identical trays side by side | spatial matching (IoU + centre distance) **and** DINOv3 cosine similarity |
| A tray is replaced with a different dish | tray-replacement detection in the tray manager (appearance change on a confirmed anchor) |

![Tracking memory](docs/images/05-tracking-memoria.jpg)

*Onboarding diagram (Spanish): without a tracker the detector's miss at t₃ breaks identity. With the anchor tracker the track goes DORMANT and is recovered as the same #7.*

### Kiosk gating (scale + vision)
- A capture fires only when the **weight** is above a minimum **and** the detected tray box has been **visually stable** for N frames, followed by a settle delay.
- **Auto-tare** handles negative or near-zero readings.
- **Drift-tare** fixes a failure seen in production: a scale zero that drifted above the minimum weight kept the kiosk "captured" forever, with every health check green, and no scans were recorded for two and a half days.
- **Speculative embedding:** the DINOv3 embedding starts during the settle delay, so the capture is ready when the gate fires.

---

## Deep dive

### Design decisions
- **One batched inference for all cameras.** On Thor, a single YOLO pass over N frames saturates the GPU once instead of N times. Tracking, embedding and rules run in separate processes for real parallelism.
- **Stateless edge.** The device persists nothing except an outbox. All history lives in the backend, so a device can be swapped without data loss.
- **Latency over completeness.** Stale frames are dropped. A late event is worth less than a dropped frame.
- **TensorRT engines are hardware-specific:** they are rebuilt per device, camera resolution and letterbox (.pt → ONNX → TensorRT).

### Failure modes found in production (and the fix)
- A tray lifted and set down again opened a new capture session, so the same dish was recorded twice seconds apart. Fixed with a re-capture guard in the backend (see the companion repo `tray-reid-pairing`).
- Scale drift froze the kiosk's capture gate. Fixed with drift-tare.
- The OpenVINO infer request was busy when a second capture overlapped. Fixed with an inference lock and speculative embedding.
- The room-camera detector found trays on only 24 of 75 kiosk frames: the camera geometry and object scale differ. Shrinking the images raised good tray boxes from 4 to 50 of 75, which led to a dedicated YOLO26n kiosk model.

### Limitations
- The deployment adapters (backend REST client with outbox, telemetry recorder, RTSP re-streaming, device provisioning) are replaced by small stubs in `edge/shared/services`, `iotlog` and `mediamtx`. Events are written to `events.jsonl`.
- Model weights and the training dataset are not included. Any 9-class Ultralytics model with the same class order runs.
- Some comments are in Spanish (the project's working language).

---

## Quickstart

```bash
pip install ultralytics supervision opencv-python numpy torch transformers pillow
cd edge
export DETECTION_MODEL_PATH=/path/to/your_yolo.pt   # 9-class model, class order as above
export EVENTS_JSONL=events.jsonl
python -c "from shared.tracking.anchor_tracker import AnchorTracker; help(AnchorTracker)"
```

## Repository structure

```
edge/
  shared/inference/        coordinator (batched multi-camera YOLO), camera workers, IPC packets
  shared/detection/        YOLO wrapper, detection worker
  shared/tracking/         AnchorTracker, CentroidTracker
  shared/embedding/        DINOv3 embedder
  shared/hardware/scales/  scale drivers (stream + print-block), waste scale worker, weight audit log
  shared/utils, system, runtime, camera, usecases   helpers: geometry, crops, drawing, env, device runtime, registry
  shared/events, services, iotlog, mediamtx         public stubs of the deployment adapters
  usecases/consumption_counter/   tray manager, item groups, interaction (touch) manager, bottle analyser, workers
  usecases/passout/        kitchen pass state machine + scale worker
kiosk/                     gating state machine, OpenVINO detector + DINOv3 embedder, scale, speculation, camera
docs/images/               architecture diagrams
```

## Credits
Ultralytics YOLO (AGPL-3.0), Roboflow supervision (MIT), DINOv3 (Meta AI), NVIDIA TensorRT / DeepStream, Intel OpenVINO. Code here: MIT (see `LICENSE`). Detector metrics quoted from the training checkpoint; weights not distributed.
