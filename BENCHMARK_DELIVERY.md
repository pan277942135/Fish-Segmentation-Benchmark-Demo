# Fish-Segmentation-Benchmark-Demo Delivery Notes

**Status:** `SOFTWARE_READY_REAL_DEVICE_VALIDATION_PENDING`

## 1. Audited Model Inventory (Bundled in `app/src/main/assets/models/`)

| Candidate | Asset Path | Size (Bytes) | SHA-256 | Runtime & Backend | Quantization & Spec | License Scope |
|---|---|---|---|---|---|---|
| **Model A** | `models/magic_touch_v2_int8.task` | 30,525,312 | `38431bc66b883404e8397f74c3579404315b9b52b04a46c6346fe906a7309b03` | `com.google.mediapipe:tasks-vision:1.3.0` (`Delegate.CPU` / `Delegate.GPU`) | INT8 Task Bundle (`setImage` + `Stroke(POSITIVE)`) | Apache-2.0 |
| **Model B** | `models/edge_sam_3x_encoder.onnx` + `models/edge_sam_3x_decoder.onnx` | 22,098,300 + 15,937,006 | Encoder: `719a498cf5b3fe9be9f01ee513e13d3915f9028aa4f23dfd30eaaa0a17143159`<br>Decoder: `83a2174d54571596913dcb7455d021e713623c3dca30a31c8c41ab98c9fb0863` | `com.microsoft.onnxruntime:onnxruntime-android:1.32.0` (`CPU` / `NNAPI`) | FP32 ONNX (`1024×1024` ResizeLongestSide + SAM norm, Box `[2,3]` + Point `[1]`) | NTU S-Lab License 1.0 (Round 1 feasibility only; commercial clearance required pre-ship) |
| **Model C** | `models/u2netp.onnx` | 4,574,861 | `309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8` | `com.microsoft.onnxruntime:onnxruntime-android:1.32.0` (`CPU` / `NNAPI`) | FP32 ONNX (`320×320` on +18% expanded Detector ROI, ImageNet norm). Generic SOD, not fish-specific. | Apache-2.0 / MIT |

## 2. Real-Device Test Procedure (HUAWEI CMS-AL20 / Android 16 / ARM64)
1. Install APK and open **FishSeg Bench**.
2. Pick a catch photo via **相册选图** (or **批量选图** for Round 03 / **示例1·示例2** for quick Round 01 sanity check).
3. Keep the same photo and run **Model A → Model B → Model C** sequentially (rotate order across rounds to reduce thermal bias).
4. For Round 02, run **冷模型** (5x) and **热模型** (10x) under **CPU 基线** (`4T`).
5. For Round 04, run **连续测试 (20次)** per model to monitor memory growth, ANR/OOM, and thermal throttling.
6. Tap **一键导出 Evidence ZIP** to save `FishSeg_Evidence_<timestamp>.zip` via Android file picker.

## 3. Evidence ZIP Structure
```
FishSeg_Benchmark_Evidence/
  manifest.json
  build_info.json
  device_info.json
  model_registry.json
  benchmark_summary.csv
  benchmark_raw.csv
  memory_samples.csv
  errors.jsonl
  images/<image_sha256>.jpg
  runs/Model_{A,B,C}/<run_id>/
    original_mask.png
    processed_mask.png
    contour_overlay.png
    contour.json
    timing.json
    memory.json
  checksums.sha256
```

## 4. Known Constraints & Pending Real-Device Validation
- No physical ARM64 Android device or ADB emulator is attached in the cloud build container; final model performance/quality/stability ranking requires real-device execution on HUAWEI CMS-AL20 and analysis of the exported Evidence ZIP.
- Detector reuses bundled offline Google ML Kit Object Detection (`17.0.2`) with contrast-saliency fallback and supports **固定提示** manual override to isolate detector variance.
