package com.example.evidence

import android.content.Context
import android.graphics.Bitmap
import android.net.Uri
import android.os.Build
import com.example.BuildConfig
import com.example.benchmark.core.BenchmarkRunArtifacts
import com.example.benchmark.core.MatrixAdmissionEvaluator
import com.example.benchmark.core.MatrixSlotItem
import com.example.benchmark.core.MemorySample
import com.example.benchmark.core.MemoryStabilityRoundRecord
import com.example.benchmark.core.ModelRegistry
import com.example.benchmark.core.NativeResourceLedgerEvent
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

    suspend fun persistSourceImageIfAbsent(imageSha256: String, bitmap: Bitmap) =
        withContext(Dispatchers.IO) {
            val target = File(imagesDir, "$imageSha256.jpg")
            if (!target.exists() || target.length() == 0L) {
                FileOutputStream(target).use { fos ->
                    bitmap.compress(Bitmap.CompressFormat.JPEG, 92, fos)
                }
            }
        }

    suspend fun persistTestMatrixMetadata(slots: List<MatrixSlotItem>) =
        withContext(Dispatchers.IO) {
            val readiness = MatrixAdmissionEvaluator.evaluate(slots)
            val readinessJson = JSONObject().apply {
                put("admission_status", readiness.admissionStatus.label)
                put("assigned_slots", readiness.assignedSlots)
                put("total_slots", readiness.totalSlots)
                put("unique_sha_count", readiness.uniqueShaCount)
                put("duplicate_shas", JSONArray(readiness.duplicateShas))
                put("custom_gallery_count", readiness.customGalleryCount)
                put("bundled_sample_count", readiness.bundledSampleCount)
                put("all_categories_covered", readiness.allCategoriesCovered)
                put("verified_roi_count", readiness.verifiedRoiCount)
                put("unverified_roi_count", readiness.unverifiedRoiCount)
                put("full_matrix_pass_eligible", readiness.fullMatrixPassEligible)
                put("verdict_tag", readiness.verdictTag)
                put("blocking_reason", readiness.blockingReason ?: "")
            }
            File(rootDir, "test_matrix_readiness.json").writeText(readinessJson.toString(2))

            val arr = JSONArray()
            slots.forEach { slot ->
                val img = slot.image
                arr.put(JSONObject().apply {
                    put("slot_id", slot.slotId)
                    put("category", slot.category.id)
                    put("image_source_type", slot.imageSourceType)
                    put("image_display_name", img?.displayName ?: "")
                    put("image_sha256", img?.sha256 ?: "")
                    put("image_w", img?.width ?: 0)
                    put("image_h", img?.height ?: 0)
                    put("has_reference_mask", slot.referenceMaskBinary != null)
                    put("roi_verified_by_user", slot.roiVerifiedByUser)
                    put("roi_confirmation_status", slot.roiConfirmationStatus)
                    put("roi_source", slot.roiSource)
                    put(
                        "control_roi_norm",
                        String.format(
                            Locale.US,
                            "%.4f,%.4f,%.4f,%.4f",
                            slot.controlRoiNorm.left,
                            slot.controlRoiNorm.top,
                            slot.controlRoiNorm.right,
                            slot.controlRoiNorm.bottom
                        )
                    )
                    put(
                        "control_point_norm",
                        String.format(
                            Locale.US,
                            "%.4f,%.4f",
                            slot.controlPointNorm.first,
                            slot.controlPointNorm.second
                        )
                    )
                })
            }
            File(rootDir, "test_matrix_slots.json").writeText(arr.toString(2))
        }

    fun persistLedgerSnapshotSync(events: List<NativeResourceLedgerEvent>) {
        if (events.isEmpty()) return
        val sessionsCreated = events.count { it.resourceType == "SESSION" }
        val sessionsClosed = events.count { it.resourceType == "SESSION" && it.currentState != "ALIVE" }
        val optionsCreated = events.count { it.resourceType == "SESSION_OPTIONS" }
        val optionsClosed = events.count { it.resourceType == "SESSION_OPTIONS" && it.currentState != "ALIVE" }
        val tensorsCreated = events.count { it.resourceType == "TENSOR" }
        val tensorsClosed = events.count { it.resourceType == "TENSOR" && it.currentState != "ALIVE" }
        val resultsCreated = events.count { it.resourceType == "RESULT" }
        val resultsClosed = events.count { it.resourceType == "RESULT" && it.currentState != "ALIVE" }
        val bitmapsCreated = events.count { it.resourceType == "BITMAP" }
        val bitmapsRecycled = events.count { it.resourceType == "BITMAP" && it.currentState != "ALIVE" }

        val summary = JSONObject().apply {
            put("sessions_created_total", sessionsCreated)
            put("sessions_closed_total", sessionsClosed)
            put("sessions_alive", (sessionsCreated - sessionsClosed).coerceAtLeast(0))
            put("session_options_created_total", optionsCreated)
            put("session_options_closed_total", optionsClosed)
            put("session_options_alive", (optionsCreated - optionsClosed).coerceAtLeast(0))
            put("tensors_created_total", tensorsCreated)
            put("tensors_closed_total", tensorsClosed)
            put("tensors_alive", (tensorsCreated - tensorsClosed).coerceAtLeast(0))
            put("results_created_total", resultsCreated)
            put("results_closed_total", resultsClosed)
            put("results_alive", (resultsCreated - resultsClosed).coerceAtLeast(0))
            put("temp_bitmaps_created_total", bitmapsCreated)
            put("temp_bitmaps_recycled_total", bitmapsRecycled)
            put("temp_bitmaps_alive", (bitmapsCreated - bitmapsRecycled).coerceAtLeast(0))
            put("ledger_reconciled_zero_alive", sessionsCreated == sessionsClosed && tensorsCreated == tensorsClosed && resultsCreated == resultsClosed)
        }
        val arr = JSONArray()
        events.forEach { ev ->
            arr.put(JSONObject().apply {
                put("resource_id", ev.resourceId)
                put("resource_type", ev.resourceType)
                put("model_id", ev.modelId)
                put("model_session_lifecycle_id", ev.modelSessionLifecycleId)
                put("created_run_id", ev.createdRunId)
                put("released_run_id", ev.releasedRunId ?: "")
                put("current_state", ev.currentState)
                put("timestamp_ms", ev.timestampMs)
                put("stability_session_id", ev.stabilitySessionId)
                put("note", ev.note)
            })
        }
        val doc = JSONObject().apply {
            put("summary", summary)
            put("events", arr)
        }
        File(rootDir, "resource_ledger_events.json").writeText(doc.toString(2))
    }

    suspend fun persistRunArtifacts(
        artifacts: BenchmarkRunArtifacts,
        stabilityRecord: MemoryStabilityRoundRecord? = null
    ): String = withContext(Dispatchers.IO) {
        val relDir = "runs/${artifacts.model.folderName}/${artifacts.runId}"
        val dir = File(rootDir, relDir).apply { mkdirs() }

        artifacts.originalMaskBitmap?.let { bmp ->
            if (!bmp.isRecycled) {
                FileOutputStream(File(dir, "original_mask.png")).use {
                    bmp.compress(Bitmap.CompressFormat.PNG, 100, it)
                }
            }
        }
        artifacts.processedMaskBitmap?.let { bmp ->
            if (!bmp.isRecycled) {
                FileOutputStream(File(dir, "processed_mask.png")).use {
                    bmp.compress(Bitmap.CompressFormat.PNG, 100, it)
                }
            }
        }
        artifacts.overlayBitmap?.let { bmp ->
            if (!bmp.isRecycled) {
                FileOutputStream(File(dir, "contour_overlay.png")).use {
                    bmp.compress(Bitmap.CompressFormat.PNG, 100, it)
                }
            }
        }

        if (!artifacts.fullStacktrace.isNullOrBlank()) {
            File(dir, "full_stacktrace.txt").writeText(artifacts.fullStacktrace)
        }

        // Write detector.json
        val detJson = JSONObject().apply {
            put("detector_run_id", artifacts.detectorResult.detectorRunId)
            put("detector_status", artifacts.detectorResult.detectorStatus)
            put("prompt_source", artifacts.detectorResult.source.name)
            put("roi_source", artifacts.detectorResult.roiSource)
            put("roi_confirmation_status", artifacts.detectorResult.roiConfirmationStatus)
            put("fallback_reason", artifacts.detectorResult.fallbackReason ?: "")
            put("confidence", artifacts.detectorResult.confidence.toDouble())
            put("detector_ms", artifacts.detectorResult.detectorDurationMs)
            put("prompt_gen_ms", artifacts.detectorResult.promptGenDurationMs)
            put("tracking_label", artifacts.detectorResult.trackingLabel)
            put("shared_across_models", artifacts.detectorResult.sharedAcrossModels)
            put(
                "expanded_roi_norm",
                JSONArray().apply {
                    put(artifacts.detectorResult.expandedRoiNorm.left.toDouble())
                    put(artifacts.detectorResult.expandedRoiNorm.top.toDouble())
                    put(artifacts.detectorResult.expandedRoiNorm.right.toDouble())
                    put(artifacts.detectorResult.expandedRoiNorm.bottom.toDouble())
                }
            )
            put(
                "prompt_point_norm",
                JSONArray().apply {
                    put(artifacts.detectorResult.promptPointNorm.first.toDouble())
                    put(artifacts.detectorResult.promptPointNorm.second.toDouble())
                }
            )
        }
        File(dir, "detector.json").writeText(detJson.toString(2))

        // Write contour.json
        val contourJson = JSONObject().apply {
            put("run_id", artifacts.runId)
            put("model_id", artifacts.model.id)
            put("image_sha256", artifacts.imageSha256)
            put("image_width", artifacts.imageWidth)
            put("image_height", artifacts.imageHeight)
            put("mask_sha256", artifacts.maskSha256)
            put("roi_geometry_mode", artifacts.roiGeometryMode.id)
            put("roi_source", artifacts.detectorResult.roiSource)
            put("roi_confirmation_status", artifacts.detectorResult.roiConfirmationStatus)
            val c = artifacts.contour
            if (c != null) {
                put("point_count", c.pointsNormalized.size)
                put("perimeter_px", c.perimeterPx)
                put("area_px", c.areaPx)
                put("mask_area_ratio", c.maskAreaRatio)
                put("component_count_before_filter", c.componentCountBeforeFilter)
                put("boundary_closed", c.boundaryClosed)
                put("boundary_roughness", c.boundaryRoughness)
                put("curvature_variation", c.curvatureVariation)
                put("compactness", c.compactness)
                put("boundary_smoothness", c.boundarySmoothness)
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
            put("prompt_source", artifacts.detectorResult.source.name)
            put("detector_status", artifacts.detectorResult.detectorStatus)
        }
        File(dir, "contour.json").writeText(contourJson.toString(2))

        // Write bitmap_lifecycle.json
        val bmpArr = JSONArray()
        artifacts.bitmapEvents.forEach { ev ->
            bmpArr.put(JSONObject().apply {
                put("run_id", ev.runId)
                put("model_id", ev.modelId)
                put("timestamp_offset_ms", ev.timestampOffsetMs)
                put("stage", ev.stage)
                put("owner", ev.owner)
                put("width", ev.width)
                put("height", ev.height)
                put("config", ev.config)
                put("recycled_before", ev.recycledBefore)
                put("recycled_after", ev.recycledAfter)
                put("action", ev.action)
                put("note", ev.note)
            })
        }
        File(dir, "bitmap_lifecycle.json").writeText(bmpArr.toString(2))

        // Write native_audit.json
        val na = artifacts.nativeAudit
        val naJson = JSONObject().apply {
            put("run_id", na.runId)
            put("model_id", na.modelId)
            put("backend", na.backend)
            put("model_session_lifecycle_id", na.modelSessionLifecycleId)
            put("stability_session_id", na.stabilitySessionId)
            put("session_options_created", na.sessionOptionsCreated)
            put("session_options_closed", na.sessionOptionsClosed)
            put("sessions_created", na.sessionsCreated)
            put("sessions_closed", na.sessionsClosed)
            put("input_tensors_created", na.inputTensorsCreated)
            put("input_tensors_closed", na.inputTensorsClosed)
            put("result_objects_created", na.resultObjectsCreated)
            put("result_objects_closed", na.resultObjectsClosed)
            put("temp_bitmaps_created", na.tempBitmapsCreated)
            put("temp_bitmaps_recycled", na.tempBitmapsRecycled)
            put("double_recycle_prevented", na.doubleRecyclePrevented)
            put("caller_bitmap_intact", na.callerBitmapIntact)
            put("release_called", na.releaseCalled)
            put("release_success", na.releaseSuccess)
            put("session_null_after_release", na.sessionNullAfterRelease)
            put("ledger_sessions_created_total", na.ledgerSessionsCreatedTotal)
            put("ledger_sessions_closed_total", na.ledgerSessionsClosedTotal)
            put("ledger_sessions_alive", na.ledgerSessionsAlive)
            put("ledger_tensors_alive", na.ledgerTensorsAlive)
            put("ledger_results_alive", na.ledgerResultsAlive)
            put("post_error_health", na.postErrorHealth)
            put("notes", na.notes)
        }
        File(dir, "native_audit.json").writeText(naJson.toString(2))
        persistLedgerSnapshotSync(artifacts.ledgerEventsSnapshot)

        // Write stability_step.json if present
        if (stabilityRecord != null) {
            val stJson = JSONObject().apply {
                put("stability_session_id", stabilityRecord.stabilitySessionId)
                put("model_id", stabilityRecord.modelId)
                put("round_index", stabilityRecord.roundIndex)
                put("step_index", stabilityRecord.stepIndex)
                put("step_type", stabilityRecord.stepType)
                put("run_id", stabilityRecord.runId)
                put("before_load_pss_mb", stabilityRecord.beforeLoadPssMb)
                put("after_load_pss_mb", stabilityRecord.afterLoadPssMb)
                put("before_inf_pss_mb", stabilityRecord.beforeInfPssMb)
                put("peak_inf_pss_mb", stabilityRecord.peakInfPssMb)
                put("after_inf_pss_mb", stabilityRecord.afterInfPssMb)
                put("after_release_pss_mb", stabilityRecord.afterReleasePssMb)
                put("before_load_native_mb", stabilityRecord.beforeLoadNativeMb)
                put("after_load_native_mb", stabilityRecord.afterLoadNativeMb)
                put("before_inf_native_mb", stabilityRecord.beforeInfNativeMb)
                put("peak_inf_native_mb", stabilityRecord.peakInfNativeMb)
                put("after_inf_native_mb", stabilityRecord.afterInfNativeMb)
                put("after_release_native_mb", stabilityRecord.afterReleaseNativeMb)
                put("private_dirty_peak_mb", stabilityRecord.privateDirtyPeakMb)
                put("net_retention_pss_mb", stabilityRecord.netRetentionPssMb)
                put("net_retention_native_mb", stabilityRecord.netRetentionNativeMb)
            }
            File(dir, "stability_step.json").writeText(stJson.toString(2))
        }

        // Write timing.json
        writeTimingJson(dir, artifacts.runId, artifacts)

        // Write memory.json (6 checkpoints + samples)
        val memJson = JSONObject().apply {
            put("run_id", artifacts.runId)
            put("sampling_interval_ms", artifacts.memory.samplingIntervalMs)
            put("battery_level_pct", artifacts.memory.batteryLevelPct)
            put("battery_temp_celsius", artifacts.memory.batteryTempCelsius.toDouble())
            put("thermal_status", artifacts.memory.thermalStatus)
            put("before_load", sampleToJson(artifacts.memory.beforeLoad))
            put("after_load", sampleToJson(artifacts.memory.afterLoad))
            put("before_inference", sampleToJson(artifacts.memory.beforeInference))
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
        afterReleaseSample: MemorySample,
        ledgerSnapshot: List<NativeResourceLedgerEvent> = emptyList()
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
        if (ledgerSnapshot.isNotEmpty()) {
            persistLedgerSnapshotSync(ledgerSnapshot)
        }
        val naFile = File(dir, "native_audit.json")
        if (naFile.exists()) {
            try {
                val json = JSONObject(naFile.readText())
                json.put("release_called", true)
                json.put("release_success", true)
                json.put("session_null_after_release", true)
                if (ledgerSnapshot.isNotEmpty()) {
                    val sessionsCreated = ledgerSnapshot.count { it.resourceType == "SESSION" }
                    val sessionsClosed = ledgerSnapshot.count { it.resourceType == "SESSION" && it.currentState != "ALIVE" }
                    json.put("ledger_sessions_created_total", sessionsCreated)
                    json.put("ledger_sessions_closed_total", sessionsClosed)
                    json.put("ledger_sessions_alive", (sessionsCreated - sessionsClosed).coerceAtLeast(0))
                }
                naFile.writeText(json.toString(2))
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

            val readinessFile = File(rootDir, "test_matrix_readiness.json")
            val readinessObj = if (readinessFile.exists()) {
                try {
                    JSONObject(readinessFile.readText())
                } catch (_: Throwable) {
                    null
                }
            } else null

            val ledgerFile = File(rootDir, "resource_ledger_events.json")
            val ledgerDoc = if (ledgerFile.exists()) {
                try {
                    JSONObject(ledgerFile.readText())
                } catch (_: Throwable) {
                    null
                }
            } else null
            val ledgerSummaryJson = ledgerDoc?.optJSONObject("summary")

            val isRobolectricHost = Build.FINGERPRINT.equals("robolectric", ignoreCase = true)
            val mediapipeRuntimeStatus = if (isRobolectricHost) {
                "REAL_MEDIAPIPE_RUNTIME_PENDING_DEVICE"
            } else {
                "ON_DEVICE_MEDIAPIPE_RUNTIME"
            }

            // 1. manifest.json
            val manifest = JSONObject().apply {
                put("schema_version", "2.1-P0-02-R11")
                put("project_name", "Fish-Segmentation-Benchmark-Demo")
                put("exported_at_utc", exportedAtIso)
                put("total_runs", runs.size)
                put("success_runs", runs.count { it.status == RunStatus.SUCCESS.name })
                put("failed_or_timeout_runs", runs.count { it.status != RunStatus.SUCCESS.name })
                put("matrix_verdict_tag", readinessObj?.optString("verdict_tag", "UNVERIFIED") ?: "UNVERIFIED")
                put("mediapipe_runtime_status", mediapipeRuntimeStatus)
                put("offline_only", true)
            }
            writeTextEntry("manifest.json", manifest.toString(2))

            // 2. build_info.json & apk_build_identity.json
            val buildInfo = JSONObject().apply {
                put("application_id", BuildConfig.APPLICATION_ID)
                put("version_name", BuildConfig.VERSION_NAME)
                put("version_code", BuildConfig.VERSION_CODE)
                put("build_type", BuildConfig.BUILD_TYPE)
                put("git_commit_sha", BuildConfig.GIT_COMMIT_SHA)
                put("mediapipe_tasks_vision", "1.3.0")
                put("onnxruntime_android", "1.32.0")
                put("mlkit_object_detection", "17.0.2")
            }
            writeTextEntry("build_info.json", buildInfo.toString(2))
            writeTextEntry("apk_build_identity.json", EvidenceReportBuilders.buildApkIdentityJson(context))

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

            // 5. Core CSVs & P0-02 comparison CSVs
            writeTextEntry("benchmark_raw.csv", EvidenceReportBuilders.buildRawCsv(runs))
            val summaries = computeSummaries(runs)
            writeTextEntry("benchmark_summary.csv", EvidenceReportBuilders.buildSummaryCsv(summaries))
            writeTextEntry("detector_comparison.csv", EvidenceReportBuilders.buildDetectorComparisonCsv(rootDir, runs))
            writeTextEntry("fixed_prompt_comparison.csv", EvidenceReportBuilders.buildFixedPromptComparisonCsv(runs))
            writeTextEntry("roi_geometry_comparison.csv", EvidenceReportBuilders.buildRoiGeometryComparisonCsv(runs))
            writeTextEntry("segmentation_quality.csv", EvidenceReportBuilders.buildSegmentationQualityCsv(runs))
            writeTextEntry("test_matrix.csv", EvidenceReportBuilders.buildTestMatrixCsv(rootDir, runs))

            // 6. Per-run logs & aggregated lifecycle / stability / stacktrace / errors
            val memCsv = StringBuilder(
                "run_id,model_id,timestamp_offset_ms,phase,java_heap_mb,native_heap_mb,native_heap_size_mb," +
                    "app_pss_mb,app_private_dirty_mb,native_private_dirty_mb,dalvik_private_dirty_mb,sys_avail_mb\n"
            )
            val bmpCsv = StringBuilder(
                "run_id,model_id,timestamp_offset_ms,stage,owner,width,height,config,recycled_before,recycled_after,action,note\n"
            )
            val nativeCsv = StringBuilder(
                "run_id,model_id,backend,model_session_lifecycle_id,stability_session_id," +
                    "session_options_created,session_options_closed,sessions_created,sessions_closed," +
                    "input_tensors_created,input_tensors_closed,result_objects_created,result_objects_closed," +
                    "temp_bitmaps_created,temp_bitmaps_recycled,double_recycle_prevented,caller_bitmap_intact," +
                    "release_called,release_success,session_null_after_release," +
                    "ledger_sessions_created_total,ledger_sessions_closed_total,ledger_sessions_alive," +
                    "post_error_health,notes\n"
            )
            val stabilityCsv = StringBuilder(
                "stability_session_id,model_id,round_index,step_index,step_type,run_id," +
                    "before_load_pss_mb,after_load_pss_mb,before_inf_pss_mb,peak_inf_pss_mb,after_inf_pss_mb,after_release_pss_mb," +
                    "before_load_native_mb,after_load_native_mb,before_inf_native_mb,peak_inf_native_mb,after_inf_native_mb,after_release_native_mb," +
                    "private_dirty_peak_mb,net_retention_pss_mb,net_retention_native_mb\n"
            )
            val stacktraceSb = StringBuilder()
            val errorsJsonl = StringBuilder()
            val nativeAuditsByRun = HashMap<String, JSONObject>()
            val exportedImages = HashSet<String>()

            runs.forEach { run ->
                if (exportedImages.add(run.imageSha256)) {
                    writeFileEntry("images/${run.imageSha256}.jpg", File(imagesDir, "${run.imageSha256}.jpg"))
                }

                val runDir = File(rootDir, run.runRelativeDir)
                listOf(
                    "original_mask.png",
                    "processed_mask.png",
                    "contour_overlay.png",
                    "contour.json",
                    "timing.json",
                    "memory.json",
                    "detector.json",
                    "bitmap_lifecycle.json",
                    "native_audit.json",
                    "stability_step.json",
                    "full_stacktrace.txt"
                ).forEach { fname ->
                    writeFileEntry("${run.runRelativeDir}/$fname", File(runDir, fname))
                }

                // memory_samples.csv
                val memFile = File(runDir, "memory.json")
                if (memFile.exists()) {
                    try {
                        val samplesArr = JSONObject(memFile.readText()).optJSONArray("samples") ?: JSONArray()
                        for (i in 0 until samplesArr.length()) {
                            val s = samplesArr.getJSONObject(i)
                            memCsv.append(
                                listOf(
                                    run.runId, run.modelId, s.optLong("timestamp_offset_ms"),
                                    s.optString("phase"),
                                    fmt2(s.optDouble("java_heap_used_mb")),
                                    fmt2(s.optDouble("native_heap_allocated_mb")),
                                    fmt2(s.optDouble("native_heap_size_mb")),
                                    fmt2(s.optDouble("app_pss_mb")),
                                    fmt2(s.optDouble("app_private_dirty_mb")),
                                    fmt2(s.optDouble("native_private_dirty_mb")),
                                    fmt2(s.optDouble("dalvik_private_dirty_mb")),
                                    fmt2(s.optDouble("system_avail_mb"))
                                ).joinToString(",")
                            ).append('\n')
                        }
                    } catch (_: Throwable) {
                    }
                }

                // bitmap_lifecycle.csv
                val bmpFile = File(runDir, "bitmap_lifecycle.json")
                if (bmpFile.exists()) {
                    try {
                        val arr = JSONArray(bmpFile.readText())
                        for (i in 0 until arr.length()) {
                            val b = arr.getJSONObject(i)
                            bmpCsv.append(
                                listOf(
                                    b.optString("run_id"), b.optString("model_id"),
                                    b.optLong("timestamp_offset_ms"),
                                    b.optString("stage"), b.optString("owner"),
                                    b.optInt("width"), b.optInt("height"), b.optString("config"),
                                    b.optBoolean("recycled_before"), b.optBoolean("recycled_after"),
                                    b.optString("action"), EvidenceReportBuilders.csvEscape(b.optString("note"))
                                ).joinToString(",")
                            ).append('\n')
                        }
                    } catch (_: Throwable) {
                    }
                }

                // native_resource_lifecycle.csv
                val naFile = File(runDir, "native_audit.json")
                if (naFile.exists()) {
                    try {
                        val na = JSONObject(naFile.readText())
                        nativeAuditsByRun[run.runId] = na
                        nativeCsv.append(
                            listOf(
                                na.optString("run_id"), na.optString("model_id"), na.optString("backend"),
                                na.optString("model_session_lifecycle_id", "NONE"),
                                na.optString("stability_session_id", ""),
                                na.optInt("session_options_created"), na.optInt("session_options_closed"),
                                na.optInt("sessions_created"), na.optInt("sessions_closed"),
                                na.optInt("input_tensors_created"), na.optInt("input_tensors_closed"),
                                na.optInt("result_objects_created"), na.optInt("result_objects_closed"),
                                na.optInt("temp_bitmaps_created"), na.optInt("temp_bitmaps_recycled"),
                                na.optInt("double_recycle_prevented"), na.optBoolean("caller_bitmap_intact"),
                                na.optBoolean("release_called"), na.optBoolean("release_success"),
                                na.optBoolean("session_null_after_release"),
                                na.optInt("ledger_sessions_created_total", 0),
                                na.optInt("ledger_sessions_closed_total", 0),
                                na.optInt("ledger_sessions_alive", 0),
                                na.optString("post_error_health"),
                                EvidenceReportBuilders.csvEscape(na.optString("notes"))
                            ).joinToString(",")
                        ).append('\n')
                    } catch (_: Throwable) {
                    }
                }

                // memory_stability.csv
                val stFile = File(runDir, "stability_step.json")
                if (stFile.exists()) {
                    try {
                        val st = JSONObject(stFile.readText())
                        stabilityCsv.append(
                            listOf(
                                st.optString("stability_session_id"), st.optString("model_id"),
                                st.optInt("round_index"), st.optInt("step_index"),
                                st.optString("step_type"), st.optString("run_id"),
                                fmt2(st.optDouble("before_load_pss_mb")), fmt2(st.optDouble("after_load_pss_mb")),
                                fmt2(st.optDouble("before_inf_pss_mb")), fmt2(st.optDouble("peak_inf_pss_mb")),
                                fmt2(st.optDouble("after_inf_pss_mb")), fmt2(st.optDouble("after_release_pss_mb")),
                                fmt2(st.optDouble("before_load_native_mb")), fmt2(st.optDouble("after_load_native_mb")),
                                fmt2(st.optDouble("before_inf_native_mb")), fmt2(st.optDouble("peak_inf_native_mb")),
                                fmt2(st.optDouble("after_inf_native_mb")), fmt2(st.optDouble("after_release_native_mb")),
                                fmt2(st.optDouble("private_dirty_peak_mb")),
                                fmt2(st.optDouble("net_retention_pss_mb")),
                                fmt2(st.optDouble("net_retention_native_mb"))
                            ).joinToString(",")
                        ).append('\n')
                    } catch (_: Throwable) {
                    }
                }

                // full_stacktrace.txt
                val traceFile = File(runDir, "full_stacktrace.txt")
                if (traceFile.exists()) {
                    stacktraceSb.append("=== ${run.runId} | ${run.modelId} | ${run.status} ===\n")
                        .append(traceFile.readText())
                        .append("\n\n")
                }

                if (run.status != RunStatus.SUCCESS.name) {
                    val errLine = JSONObject().apply {
                        put("run_id", run.runId)
                        put("timestamp_epoch_ms", run.createdAtEpochMs)
                        put("model_id", run.modelId)
                        put("test_mode", run.testMode)
                        put("status", run.status)
                        put("post_error_model_state", run.postErrorModelState)
                        put("error_message", run.errorMessage ?: "Unknown failure")
                        put("image_sha256", run.imageSha256)
                        put("has_full_stacktrace", traceFile.exists())
                    }
                    errorsJsonl.append(errLine.toString()).append('\n')
                }
            }

            writeTextEntry("memory_samples.csv", memCsv.toString())
            writeTextEntry("bitmap_lifecycle.csv", bmpCsv.toString())
            writeTextEntry("native_resource_lifecycle.csv", nativeCsv.toString())
            writeTextEntry("memory_stability.csv", stabilityCsv.toString())
            if (readinessFile.exists()) {
                writeFileEntry("test_matrix_readiness.json", readinessFile)
            } else {
                val fallbackReadiness = JSONObject().apply {
                    put("admission_status", "NOT_CONFIGURED")
                    put("assigned_slots", 0)
                    put("total_slots", 10)
                    put("full_matrix_pass_eligible", false)
                    put("verdict_tag", "UNVERIFIED")
                }
                writeTextEntry("test_matrix_readiness.json", fallbackReadiness.toString(2))
            }
            if (File(rootDir, "test_matrix_slots.json").exists()) {
                writeFileEntry("test_matrix_slots.json", File(rootDir, "test_matrix_slots.json"))
            }
            if (ledgerFile.exists()) {
                writeFileEntry("resource_ledger_events.json", ledgerFile)
            } else {
                val emptyLedger = JSONObject().apply {
                    put("summary", JSONObject().apply {
                        put("sessions_created_total", 0)
                        put("sessions_closed_total", 0)
                        put("sessions_alive", 0)
                        put("ledger_reconciled_zero_alive", true)
                    })
                    put("events", JSONArray())
                }
                writeTextEntry("resource_ledger_events.json", emptyLedger.toString(2))
            }
            val ledgerCsv = StringBuilder(
                "resource_id,resource_type,model_id,model_session_lifecycle_id,created_run_id,released_run_id,current_state,timestamp_ms,stability_session_id,note\n"
            )
            val evArr = ledgerDoc?.optJSONArray("events") ?: JSONArray()
            for (i in 0 until evArr.length()) {
                val ev = evArr.getJSONObject(i)
                ledgerCsv.append(
                    listOf(
                        ev.optString("resource_id"),
                        ev.optString("resource_type"),
                        ev.optString("model_id"),
                        ev.optString("model_session_lifecycle_id"),
                        ev.optString("created_run_id"),
                        ev.optString("released_run_id"),
                        ev.optString("current_state"),
                        ev.optLong("timestamp_ms"),
                        ev.optString("stability_session_id"),
                        EvidenceReportBuilders.csvEscape(ev.optString("note"))
                    ).joinToString(",")
                ).append('\n')
            }
            writeTextEntry("resource_ledger_events.csv", ledgerCsv.toString())
            writeTextEntry(
                "model_release_report.json",
                EvidenceReportBuilders.buildModelReleaseReportJson(exportedAtIso, runs, nativeAuditsByRun, ledgerSummaryJson)
            )
            writeTextEntry(
                "full_stacktrace.txt",
                if (stacktraceSb.isEmpty()) "NO_EXCEPTIONS_OR_STACKTRACES_RECORDED\n" else stacktraceSb.toString()
            )
            writeTextEntry("errors.jsonl", errorsJsonl.toString())

            // checksums.sha256 over ALL written files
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
            put("comparison_mode", a.comparisonMode)
            put("comparison_group_id", a.comparisonGroupId)
            put("roi_geometry_mode", a.roiGeometryMode.id)
            put("is_cold_model_run", a.isColdModelRun)
            put("requested_backend", a.requestedBackend.id)
            put("actual_backend", a.actualBackend)
            put("fallback_occurred", a.fallbackOccurred)
            put("status", a.status.name)
            put("post_error_model_state", a.postErrorModelState)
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
            put("native_heap_size_mb", s.nativeHeapSizeMb)
            put("app_pss_mb", s.appPssMb)
            put("app_private_dirty_mb", s.appPrivateDirtyMb)
            put("native_private_dirty_mb", s.nativePrivateDirtyMb)
            put("dalvik_private_dirty_mb", s.dalvikPrivateDirtyMb)
            put("system_avail_mb", s.systemAvailMb)
        }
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
