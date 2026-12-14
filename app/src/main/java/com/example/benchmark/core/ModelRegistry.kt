package com.example.benchmark.core

object ModelRegistry {
    val specs: Map<CandidateModel, ModelResourceSpec> = mapOf(
        CandidateModel.MODEL_A_MAGICTOUCH to ModelResourceSpec(
            model = CandidateModel.MODEL_A_MAGICTOUCH,
            version = "MagicTouch V2 (interactive_segmenter_v2/int8/1)",
            commitOrRelease = "2026-06-11 Google Storage Release / tasks-vision 1.3.0",
            sourceOrigin = "Google MediaPipe Solutions (Official Pretrained)",
            downloadUrl = "https://storage.googleapis.com/mediapipe-models/interactive_segmenter_v2/magic_touch/int8/1/interactive_segmentation.task",
            assetPaths = listOf("models/magic_touch_v2_int8.task"),
            sha256ByAsset = mapOf(
                "models/magic_touch_v2_int8.task" to "38431bc66b883404e8397f74c3579404315b9b52b04a46c6346fe906a7309b03"
            ),
            totalSizeBytes = 30_525_312L,
            quantization = "INT8 (Task Bundle)",
            inputResolution = "512×512 internal (MediaPipe MPImage auto-resize)",
            inputTensors = "MPImage (ARGB_8888) + Stroke(BrushMode.POSITIVE, NormalizedKeypoint(x,y))",
            outputTensors = "MPImage (IMAGE_FORMAT_VEC32F1 float32 confidence mask)",
            preprocessingSpec = "MediaPipe Tasks Vision ImageFrame normalization + positive stroke prompt",
            runtimeEngine = "com.google.mediapipe:tasks-vision:1.3.0 (LiteRT)",
            supportedBackends = listOf(InferenceBackend.CPU, InferenceBackend.GPU),
            licenseName = "Apache-2.0",
            licenseScope = "Permissive open-source test & commercial evaluation; verify redistribution terms prior to ship."
        ),
        CandidateModel.MODEL_B_EDGESAM to ModelResourceSpec(
            model = CandidateModel.MODEL_B_EDGESAM,
            version = "EdgeSAM-3x (ONNX Encoder + Decoder)",
            commitOrRelease = "chongzhou96/EdgeSAM HuggingFace Space weights",
            sourceOrigin = "chongzhou96/EdgeSAM Official ONNX Export",
            downloadUrl = "https://huggingface.co/spaces/chongzhou/EdgeSAM/resolve/main/weights/edge_sam_3x_{encoder,decoder}.onnx",
            assetPaths = listOf(
                "models/edge_sam_3x_encoder.onnx",
                "models/edge_sam_3x_decoder.onnx"
            ),
            sha256ByAsset = mapOf(
                "models/edge_sam_3x_encoder.onnx" to "719a498cf5b3fe9be9f01ee513e13d3915f9028aa4f23dfd30eaaa0a17143159",
                "models/edge_sam_3x_decoder.onnx" to "83a2174d54571596913dcb7455d021e713623c3dca30a31c8c41ab98c9fb0863"
            ),
            totalSizeBytes = 22_098_300L + 15_937_006L,
            quantization = "FP32 ONNX (opset 11)",
            inputResolution = "1024×1024 (ResizeLongestSide + bottom-right zero pad)",
            inputTensors = "Encoder: image [1,3,1024,1024] | Decoder: image_embeddings [1,256,64,64], point_coords [1,N,2], point_labels [1,N]",
            outputTensors = "Encoder: image_embeddings [1,256,64,64] | Decoder: scores [1,M], masks [1,M,256,256]",
            preprocessingSpec = "RGB [0..255], mean=[123.675,116.28,103.53], std=[58.395,57.12,57.375], NCHW, box labels [2,3] + center [1]",
            runtimeEngine = "com.microsoft.onnxruntime:onnxruntime-android:1.32.0",
            supportedBackends = listOf(InferenceBackend.CPU, InferenceBackend.NNAPI),
            licenseName = "NTU S-Lab License 1.0 (Research / Non-Commercial by default)",
            licenseScope = "Approved for Round 1 technical feasibility benchmark only; requires commercial license clearance before production."
        ),
        CandidateModel.MODEL_C_U2NETP to ModelResourceSpec(
            model = CandidateModel.MODEL_C_U2NETP,
            version = "U²-NetP (u2netp.onnx, ~4.36 MiB)",
            commitOrRelease = "xuebinqin/U-2-Net via danielgatis/rembg v0.0.0",
            sourceOrigin = "U-2-Net Official Pretrained Weights (ONNX Export)",
            downloadUrl = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx",
            assetPaths = listOf("models/u2netp.onnx"),
            sha256ByAsset = mapOf(
                "models/u2netp.onnx" to "309c8469258dda742793dce0ebea8e6dd393174f89934733ecc8b14c76f4ddd8"
            ),
            totalSizeBytes = 4_574_861L,
            quantization = "FP32 ONNX",
            inputResolution = "320×320 on Expanded Detector ROI (+18% margin)",
            inputTensors = "input.1 [1,3,320,320] float32",
            outputTensors = "1959 (d0 saliency sigmoid) [1,1,320,320] float32",
            preprocessingSpec = "Crop expanded Detector ROI, resize 320×320 RGB [0..1], ImageNet mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225], NCHW",
            runtimeEngine = "com.microsoft.onnxruntime:onnxruntime-android:1.32.0",
            supportedBackends = listOf(InferenceBackend.CPU, InferenceBackend.NNAPI),
            licenseName = "Apache-2.0 (xuebinqin/U-2-Net) / MIT (rembg export)",
            licenseScope = "Generic Salient Object Detection (SOD) model evaluated inside fish Detector ROI; NOT a fish-specific semantic model.",
            isSaliencyModel = true
        )
    )

    fun allSpecs(): List<ModelResourceSpec> = listOf(
        specs.getValue(CandidateModel.MODEL_A_MAGICTOUCH),
        specs.getValue(CandidateModel.MODEL_B_EDGESAM),
        specs.getValue(CandidateModel.MODEL_C_U2NETP)
    )
}
