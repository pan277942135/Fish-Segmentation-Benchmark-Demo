package com.example.evidence

import android.content.Context
import android.graphics.Bitmap
import android.net.Uri
import android.os.Build
import com.example.BuildConfig
import com.example.benchmark.core.BenchmarkRunArtifacts
import com.example.benchmark.core.MemorySample
import com.example.benchmark.core.ModelRegistry
import com.example.benchmark.core.RunStatus
import com.example.data.BenchmarkRunEntity
import com.example.data.ModelAggregateStats
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.json.JSONArray
import org.json.JSONObject
import java.io.BufferedOutputStream
import java.io.File
import java.io.FileOutputStream
import java.security.MessageDigest
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream
import kotlin.math.ceil

class EvidenceDiskStore(private val context: Context) {

    private val rootDir: File
        get() = File(context.filesDir, "evidence_store").apply { mkdirs() }

    private val imagesDir: File
        get() = File(rootDir, "images").apply { mkdirs() }

    private val runsDir: File
        get() = File(rootDir, "runs").apply { mkdirs() }

    suspend fun persistSourceImageIfAbsent(imageSha256: String, bitmap: Bitmap) =
        withContext(Dispatchers.IO) {
            val target = File(imagesDir, "$imageSha256.jpg")
            if (!target.exists() || target.length() == 0L) {
                FileOutputStream(target).use { fos ->
                    bitmap.compress(Bitmap.CompressFormat.JPEG, 92, fos)
                }
            }
        }

    suspend fun persistRunArtifacts(artifacts: BenchmarkRunArtifacts): String =
        withContext(Dispatchers.IO) {
            val relDir = "runs/${artifacts.model.folderName}/${artifacts.runId}"
            val dir = File(rootDir, relDir).apply { mkdirs() }

            artifacts.originalMaskBitmap?.let { bmp ->
                FileOutputStream(File(dir, "original_mask.png")).use {
                    bmp.compress(Bitmap.CompressFormat.PNG, 100, it)
                }
            }
            artifacts.processedMaskBitmap?.let { bmp ->
                FileOutputStream(File(dir, "processed_mask.png")).use {
                    bmp.compress(Bitmap.CompressFormat.PNG, 100, it)
                }
            }
            artifacts.overlayBitmap?.let { bmp ->
                FileOutputStream(File(dir, "contour_overlay.png")).use {
                    bmp.compress(Bitmap.CompressFormat.PNG, 100, it)
                }
            }

            // Write contour.json
            val contourJson = JSONObject().apply {
                put("run_id", artifacts.runId)
                put("model_id", artifacts.model.id)
                put("image_sha256", artifacts.imageSha256)
                put("image_width", artifacts.imageWidth)
                put("image_height", artifacts.imageHeight)
                put("mask_sha256", artifacts.maskSha256)
                val c = artifacts.contour
                if (c != null) {
                    put("point_count", c.pointsNormalized.size)
                    put("perimeter_px", c.perimeterPx)
                    put("area_px", c.areaPx)
                    put("mask_area_ratio", c.maskAreaRatio)
                    put("component_count_before_filter", c.componentCountBeforeFilter)
                    val normArr = JSONArray()
                    c.pointsNormalized.forEach { pt ->
                        normArr.put(JSONArray().apply {
                            put(pt.x.toDouble())
                            put(pt.y.toDouble())
                        })
                    }
                    put("points_normalized", normArr)
                    val pxArr = JSONArray()
                    c.pointsPixel.forEach { pt ->
                        pxArr.put(JSONArray().apply {
                            put(pt.x.toDouble())
                            put(pt.y.toDouble())
                        })
                    }
                    put("points_pixel", pxArr)
                } else {
                    put("point_count", 0)
                    put("points_normalized", JSONArray())
                    put("points_pixel", JSONArray())
                }
                put("detector_box_norm", JSONArray().apply {
                    put(artifacts.detectorResult.boundingBoxNorm.left.toDouble())
                    put(artifacts.detectorResult.boundingBoxNorm.top.toDouble())
                    put(artifacts.detectorResult.boundingBoxNorm.right.toDouble())
                    put(artifacts.detectorResult.boundingBoxNorm.bottom.toDouble())
                })
                put("prompt_point_norm", JSONArray().apply {
                    put(artifacts.detectorResult.promptPointNorm.first.toDouble())
                    put(artifacts.detectorResult.promptPointNorm.second.toDouble())
                })
                put("prompt_source", artifacts.detectorResult.source.name)
            }
            File(dir, "contour.json").writeText(contourJson.toString(2))

            // Write timing.json
            writeTimingJson(dir, artifacts.runId, artifacts)

            // Write memory.json
            val memJson = JSONObject().apply {
                put("run_id", artifacts.runId)
                put("sampling_interval_ms", artifacts.memory.samplingIntervalMs)
                put("battery_level_pct", artifacts.memory.batteryLevelPct)
                put("battery_temp_celsius", artifacts.memory.batteryTempCelsius.toDouble())
                put("thermal_status", artifacts.memory.thermalStatus)
                put("before_load", sampleToJson(artifacts.memory.beforeLoad))
                put("after_load", sampleToJson(artifacts.memory.afterLoad))
                put("during_inference_peak", sampleToJson(artifacts.memory.duringInferencePeak))
                put("after_inference", sampleToJson(artifacts.memory.afterInference))
                put("after_release", sampleToJson(artifacts.memory.afterRelease))
                val arr = JSONArray()
                artifacts.memory.samples.forEach { arr.put(sampleToJson(it)) }
                put("samples", arr)
            }
            File(dir, "memory.json").writeText(memJson.toString(2))

            relDir
        }

    suspend fun updateTimingJsonDrawObservation(
        runRelativeDir: String,
        uiDrawMs: Double,
        segToVisibleMs: Double,
        e2eMs: Double
    ) = withContext(Dispatchers.IO) {
        val file = File(File(rootDir, runRelativeDir), "timing.json")
        if (!file.exists()) return@withContext
        try {
            val json = JSONObject(file.readText())
            json.put("UI_FIRST_FRAME_DRAW_MS", uiDrawMs)
            json.put("SEGMENT_TO_CONTOUR_VISIBLE_MS", segToVisibleMs)
            json.put("FULL_TEST_E2E_MS", e2eMs)
            file.writeText(json.toString(2))
        } catch (_: Throwable) {
        }
    }

    suspend fun updateMemoryAndTimingRelease(
        runRelativeDir: String,
        releaseMs: Double,
        afterReleaseSample: MemorySample
    ) = withContext(Dispatchers.IO) {
        val dir = File(rootDir, runRelativeDir)
        val timingFile = File(dir, "timing.json")
        if (timingFile.exists()) {
            try {
                val json = JSONObject(timingFile.readText())
                json.put("MODEL_RELEASE_MS", releaseMs)
                timingFile.writeText(json.toString(2))
            } catch (_: Throwable) {
            }
        }
        val memFile = File(dir, "memory.json")
        if (memFile.exists()) {
            try {
                val json = JSONObject(memFile.readText())
                json.put("after_release", sampleToJson(afterReleaseSample))
                memFile.writeText(json.toString(2))
            } catch (_: Throwable) {
            }
        }
    }

    fun getRunOverlayFile(runRelativeDir: String): File =
        File(File(rootDir, runRelativeDir), "contour_overlay.png")

    fun getRunProcessedMaskFile(runRelativeDir: String): File =
        File(File(rootDir, runRelativeDir), "processed_mask.png")

    fun getRunOriginalMaskFile(runRelativeDir: String): File =
        File(File(rootDir, runRelativeDir), "original_mask.png")

    suspend fun clearAllArtifacts() = withContext(Dispatchers.IO) {
        rootDir.deleteRecursively()
        rootDir.mkdirs()
    }

    suspend fun exportEvidenceZipToUri(
        destinationUri: Uri,
        runs: List<BenchmarkRunEntity>
    ): ExportOutcome = withContext(Dispatchers.IO) {
        val prefix = "FishSeg_Benchmark_Evidence"
        val checksums = mutableListOf<Pair<String, String>>()
        val isoFmt = SimpleDateFormat("yyyy-MM-dd'T'HH:mm:ss'Z'", Locale.US).apply {
            timeZone = TimeZone.getTimeZone("UTC")
        }
        val exportedAtIso = isoFmt.format(Date())

        val outStream = context.contentResolver.openOutputStream(destinationUri)
            ?: error("无法打开目标导出文件")

        var exportedFiles = 0
        ZipOutputStream(BufferedOutputStream(outStream)).use { zos ->
            fun writeTextEntry(relPath: String, content: String) {
                val bytes = content.toByteArray(Charsets.UTF_8)
                val fullPath = "$prefix/$relPath"
                zos.putNextEntry(ZipEntry(fullPath))
                zos.write(bytes)
                zos.closeEntry()
                checksums.add(sha256Hex(bytes) to fullPath)
                exportedFiles++
            }

            fun writeFileEntry(relPath: String, file: File) {
                if (!file.exists()) return
                val bytes = file.readBytes()
                val fullPath = "$prefix/$relPath"
                zos.putNextEntry(ZipEntry(fullPath))
                zos.write(bytes)
                zos.closeEntry()
                checksums.add(sha256Hex(bytes) to fullPath)
                exportedFiles++
            }

            // 1. manifest.json
            val manifest = JSONObject().apply {
                put("schema_version", "1.0")
                put("project_name", "Fish-Segmentation-Benchmark-Demo")
                put("exported_at_utc", exportedAtIso)
                put("total_runs", runs.size)
                put("success_runs", runs.count { it.status == RunStatus.SUCCESS.name })
                put("failed_or_timeout_runs", runs.count { it.status != RunStatus.SUCCESS.name })
                put("offline_only", true)
            }
            writeTextEntry("manifest.json", manifest.toString(2))

            // 2. build_info.json
            val buildInfo = JSONObject().apply {
                put("application_id", BuildConfig.APPLICATION_ID)
                put("version_name", BuildConfig.VERSION_NAME)
                put("version_code", BuildConfig.VERSION_CODE)
                put("build_type", BuildConfig.BUILD_TYPE)
                put("mediapipe_tasks_vision", "1.3.0")
                put("onnxruntime_android", "1.32.0")
                put("mlkit_object_detection", "17.0.2")
            }
            writeTextEntry("build_info.json", buildInfo.toString(2))

            // 3. device_info.json
            val deviceInfo = JSONObject().apply {
                put("manufacturer", Build.MANUFACTURER)
                put("brand", Build.BRAND)
                put("model", Build.MODEL)
                put("device", Build.DEVICE)
                put("hardware", Build.HARDWARE)
                put("android_release", Build.VERSION.RELEASE)
                put("sdk_int", Build.VERSION.SDK_INT)
                put("supported_abis", JSONArray(Build.SUPPORTED_ABIS.toList()))
                put("cpu_cores", Runtime.getRuntime().availableProcessors())
            }
            writeTextEntry("device_info.json", deviceInfo.toString(2))

            // 4. model_registry.json
            val regArr = JSONArray()
            ModelRegistry.allSpecs().forEach { spec ->
                regArr.put(JSONObject().apply {
                    put("model_id", spec.model.id)
                    put("short_code", spec.model.shortCode)
                    put("display_name", spec.model.displayName)
                    put("version", spec.version)
                    put("commit_or_release", spec.commitOrRelease)
                    put("source_origin", spec.sourceOrigin)
                    put("download_url", spec.downloadUrl)
                    put("total_size_bytes", spec.totalSizeBytes)
                    put("quantization", spec.quantization)
                    put("input_resolution", spec.inputResolution)
                    put("input_tensors", spec.inputTensors)
                    put("output_tensors", spec.outputTensors)
                    put("preprocessing_spec", spec.preprocessingSpec)
                    put("runtime_engine", spec.runtimeEngine)
                    put("license_name", spec.licenseName)
                    put("license_scope", spec.licenseScope)
                    put("is_saliency_model", spec.isSaliencyModel)
                    val shaObj = JSONObject()
                    spec.sha256ByAsset.forEach { (k, v) -> shaObj.put(k, v) }
                    put("sha256_by_asset", shaObj)
                })
            }
            writeTextEntry("model_registry.json", regArr.toString(2))

            // 5. benchmark_raw.csv
            writeTextEntry("benchmark_raw.csv", buildRawCsv(runs))

            // 6. benchmark_summary.csv (recomputed strictly from raw records)
            val summaries = computeSummaries(runs)
            writeTextEntry("benchmark_summary.csv", buildSummaryCsv(summaries))

            // 7. memory_samples.csv & 8. errors.jsonl & 9. per-run artifacts
            val memCsv = StringBuilder("run_id,model_id,timestamp_offset_ms,phase,java_heap_mb,native_heap_mb,app_pss_mb,sys_avail_mb\n")
            val errorsJsonl = StringBuilder()

            val exportedImages = HashSet<String>()
            runs.forEach { run ->
                if (exportedImages.add(run.imageSha256)) {
                    val imgFile = File(imagesDir, "${run.imageSha256}.jpg")
                    writeFileEntry("images/${run.imageSha256}.jpg", imgFile)
                }

                val runDir = File(rootDir, run.runRelativeDir)
                listOf(
                    "original_mask.png",
                    "processed_mask.png",
                    "contour_overlay.png",
                    "contour.json",
                    "timing.json",
                    "memory.json"
                ).forEach { fname ->
                    writeFileEntry("${run.runRelativeDir}/$fname", File(runDir, fname))
                }

                // Append memory samples to memory_samples.csv
                val memFile = File(runDir, "memory.json")
                if (memFile.exists()) {
                    try {
                        val mJson = JSONObject(memFile.readText())
                        val samplesArr = mJson.optJSONArray("samples") ?: JSONArray()
                        for (i in 0 until samplesArr.length()) {
                            val s = samplesArr.getJSONObject(i)
                            memCsv.append(
                                "${run.runId},${run.modelId},${s.optLong("timestamp_offset_ms")}," +
                                    "${s.optString("phase")}," +
                                    "${fmt2(s.optDouble("java_heap_used_mb"))}," +
                                    "${fmt2(s.optDouble("native_heap_allocated_mb"))}," +
                                    "${fmt2(s.optDouble("app_pss_mb"))}," +
                                    "${fmt2(s.optDouble("system_avail_mb"))}\n"
                            )
                        }
                    } catch (_: Throwable) {
                    }
                }

                if (run.status != RunStatus.SUCCESS.name) {
                    val errLine = JSONObject().apply {
                        put("run_id", run.runId)
                        put("timestamp_epoch_ms", run.createdAtEpochMs)
                        put("model_id", run.modelId)
                        put("test_mode", run.testMode)
                        put("status", run.status)
                        put("error_message", run.errorMessage ?: "Unknown failure")
                        put("image_sha256", run.imageSha256)
                    }
                    errorsJsonl.append(errLine.toString()).append('\n')
                }
            }

            writeTextEntry("memory_samples.csv", memCsv.toString())
            writeTextEntry("errors.jsonl", errorsJsonl.toString())

            // 10. checksums.sha256 (integrity manifest over all written entries)
            val checksumContent = checksums.joinToString("\n") { (hash, path) -> "$hash  $path" } + "\n"
            zos.putNextEntry(ZipEntry("$prefix/checksums.sha256"))
            zos.write(checksumContent.toByteArray(Charsets.UTF_8))
            zos.closeEntry()
            exportedFiles++
        }

        ExportOutcome(fileCount = exportedFiles, runCount = runs.size)
    }

    private fun writeTimingJson(dir: File, runId: String, a: BenchmarkRunArtifacts) {
        val json = JSONObject().apply {
            put("run_id", runId)
            put("model_id", a.model.id)
            put("test_mode", a.testMode.id)
            put("is_cold_model_run", a.isColdModelRun)
            put("requested_backend", a.requestedBackend.id)
            put("actual_backend", a.actualBackend)
            put("fallback_occurred", a.fallbackOccurred)
            put("status", a.status.name)
            put("MODEL_INIT_MS", a.timings.modelInitMs)
            put("PREPROCESS_DECODE_MS", a.timings.preprocessDecodeMs)
            put("DETECTOR_MS", a.timings.detectorMs)
            put("PROMPT_GENERATION_MS", a.timings.promptGenerationMs)
            put("SEGMENT_PREPROCESS_MS", a.timings.segmentPreprocessMs)
            put("SEGMENT_INFERENCE_MS", a.timings.segmentInferenceMs)
            put("MASK_POSTPROCESS_MS", a.timings.maskPostprocessMs)
            put("CONTOUR_GENERATION_MS", a.timings.contourGenerationMs)
            put("UI_FIRST_FRAME_DRAW_MS", a.timings.uiFirstFrameDrawMs)
            put("SEGMENT_TO_CONTOUR_VISIBLE_MS", a.timings.segmentToContourVisibleMs)
            put("FULL_TEST_E2E_MS", a.timings.fullTestE2eMs)
            put("MODEL_RELEASE_MS", a.timings.modelReleaseMs)
            a.timings.encoderExecMs?.let { put("EDGESAM_ENCODER_EXEC_MS", it) }
            a.timings.encoderOutputReadMs?.let { put("EDGESAM_ENCODER_READ_MS", it) }
            a.timings.decoderExecMs?.let { put("EDGESAM_DECODER_EXEC_MS", it) }
            a.timings.decoderOutputReadMs?.let { put("EDGESAM_DECODER_READ_MS", it) }
        }
        File(dir, "timing.json").writeText(json.toString(2))
    }

    private fun sampleToJson(s: MemorySample?): JSONObject {
        if (s == null) return JSONObject()
        return JSONObject().apply {
            put("timestamp_offset_ms", s.timestampOffsetMs)
            put("phase", s.phase)
            put("java_heap_used_mb", s.javaHeapUsedMb)
            put("native_heap_allocated_mb", s.nativeHeapAllocatedMb)
            put("app_pss_mb", s.appPssMb)
            put("system_avail_mb", s.systemAvailMb)
        }
    }

    private fun buildRawCsv(runs: List<BenchmarkRunEntity>): String {
        val sb = StringBuilder()
        sb.append(
            "run_id,created_at_ms,model_id,model_short,test_mode,is_cold_model,fixed_prompt," +
                "requested_backend,actual_backend,fallback,status,error_message,image_sha256,mask_sha256," +
                "image_w,image_h,input_res,threads,prompt_source,model_init_ms,decode_ms,detector_ms," +
                "prompt_gen_ms,seg_pre_ms,seg_inf_ms,enc_exec_ms,enc_read_ms,dec_exec_ms,dec_read_ms," +
                "mask_post_ms,contour_ms,ui_draw_ms,seg_to_visible_ms,full_e2e_ms,release_ms," +
                "java_heap_peak_mb,native_heap_peak_mb,pss_peak_mb,battery_pct,battery_temp_c,thermal,contour_pts,mask_area_ratio\n"
        )
        runs.forEach { r ->
            sb.append(
                listOf(
                    r.runId, r.createdAtEpochMs, r.modelId, r.modelShortCode, r.testMode,
                    r.isColdModelRun, r.isFixedManualPrompt, r.requestedBackend, r.actualBackend,
                    r.fallbackOccurred, r.status, csvEscape(r.errorMessage ?: ""),
                    r.imageSha256, r.maskSha256, r.imageWidth, r.imageHeight,
                    csvEscape(r.modelInputResolution), csvEscape(r.threadConfig), r.promptSource,
                    fmt2(r.modelInitMs), fmt2(r.preprocessDecodeMs), fmt2(r.detectorMs),
                    fmt2(r.promptGenerationMs), fmt2(r.segmentPreprocessMs), fmt2(r.segmentInferenceMs),
                    r.encoderExecMs?.let { fmt2(it) } ?: "",
                    r.encoderOutputReadMs?.let { fmt2(it) } ?: "",
                    r.decoderExecMs?.let { fmt2(it) } ?: "",
                    r.decoderOutputReadMs?.let { fmt2(it) } ?: "",
                    fmt2(r.maskPostprocessMs), fmt2(r.contourGenerationMs), fmt2(r.uiFirstFrameDrawMs),
                    fmt2(r.segmentToContourVisibleMs), fmt2(r.fullTestE2eMs), fmt2(r.modelReleaseMs),
                    fmt2(r.javaHeapPeakMb), fmt2(r.nativeHeapPeakMb), fmt2(r.appPssPeakMb),
                    r.batteryLevelPct, r.batteryTempCelsius, r.thermalStatus,
                    r.contourPointCount, String.format(Locale.US, "%.4f", r.maskAreaRatio)
                ).joinToString(",")
            ).append('\n')
        }
        return sb.toString()
    }

    private fun buildSummaryCsv(summaries: List<ModelAggregateStats>): String {
        val sb = StringBuilder()
        sb.append(
            "model_id,model_short,is_cold_model,requested_backend,total_runs,success_runs,failed_runs," +
                "p50_seg_to_visible_ms,p90_seg_to_visible_ms,mean_seg_to_visible_ms,max_seg_to_visible_ms," +
                "p50_e2e_ms,p90_e2e_ms,mean_init_ms,peak_pss_mb\n"
        )
        summaries.forEach { s ->
            sb.append(
                listOf(
                    s.modelId, s.modelShortCode, s.isColdModelRun, s.requestedBackend,
                    s.totalRuns, s.successRuns, s.failedRuns,
                    fmt2(s.p50SegToVisibleMs), fmt2(s.p90SegToVisibleMs),
                    fmt2(s.meanSegToVisibleMs), fmt2(s.maxSegToVisibleMs),
                    fmt2(s.p50E2eMs), fmt2(s.p90E2eMs),
                    fmt2(s.meanInitMs), fmt2(s.peakPssMb)
                ).joinToString(",")
            ).append('\n')
        }
        return sb.toString()
    }

    private fun csvEscape(value: String): String {
        val clean = value.replace("\n", " ").replace("\r", " ")
        return if (clean.contains(',') || clean.contains('"')) {
            "\"${clean.replace("\"", "\"\"")}\""
        } else clean
    }

    private fun fmt2(v: Double): String = String.format(Locale.US, "%.2f", v)

    private fun sha256Hex(bytes: ByteArray): String =
        MessageDigest.getInstance("SHA-256").digest(bytes).joinToString("") { "%02x".format(it) }

    companion object {
        fun computeSummaries(runs: List<BenchmarkRunEntity>): List<ModelAggregateStats> {
            return runs.groupBy { Triple(it.modelId, it.isColdModelRun, it.requestedBackend) }
                .values
                .map { group ->
                    val first = group.first()
                    val successes = group.filter { it.status == RunStatus.SUCCESS.name }
                    val segVals = successes.map { it.segmentToContourVisibleMs }.sorted()
                    val e2eVals = successes.map { it.fullTestE2eMs }.sorted()
                    ModelAggregateStats(
                        modelId = first.modelId,
                        modelShortCode = first.modelShortCode,
                        isColdModelRun = first.isColdModelRun,
                        requestedBackend = first.requestedBackend,
                        totalRuns = group.size,
                        successRuns = successes.size,
                        failedRuns = group.size - successes.size,
                        p50SegToVisibleMs = percentile(segVals, 0.50),
                        p90SegToVisibleMs = percentile(segVals, 0.90),
                        meanSegToVisibleMs = if (segVals.isEmpty()) 0.0 else segVals.average(),
                        maxSegToVisibleMs = segVals.maxOrNull() ?: 0.0,
                        p50E2eMs = percentile(e2eVals, 0.50),
                        p90E2eMs = percentile(e2eVals, 0.90),
                        meanInitMs = if (successes.isEmpty()) 0.0 else successes.map { it.modelInitMs }.average(),
                        peakPssMb = group.maxOfOrNull { it.appPssPeakMb } ?: 0.0
                    )
                }
                .sortedWith(compareBy({ it.modelShortCode }, { it.isColdModelRun }, { it.requestedBackend }))
        }

        fun percentile(sortedValues: List<Double>, p: Double): Double {
            if (sortedValues.isEmpty()) return 0.0
            val idx = ceil(p * sortedValues.size).toInt().coerceIn(1, sortedValues.size) - 1
            return sortedValues[idx]
        }
    }
}

data class ExportOutcome(val fileCount: Int, val runCount: Int)
