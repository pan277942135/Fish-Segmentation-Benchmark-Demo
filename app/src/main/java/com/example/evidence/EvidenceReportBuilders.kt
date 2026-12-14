package com.example.evidence

import android.content.Context
import android.os.Build
import com.example.BuildConfig
import com.example.benchmark.core.ModelRegistry
import com.example.benchmark.core.PromptSource
import com.example.benchmark.core.RoiGeometryMode
import com.example.benchmark.core.RunStatus
import com.example.data.BenchmarkRunEntity
import com.example.data.ModelAggregateStats
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.security.MessageDigest
import java.util.Locale

internal object EvidenceReportBuilders {

    @Volatile
    private var cachedApkSha256: String? = null

    fun buildApkIdentityJson(context: Context): String {
        val apkPath = context.applicationInfo?.sourceDir ?: ""
        val apkFile = if (apkPath.isNotBlank()) File(apkPath) else null
        val apkSize = if (apkFile != null && apkFile.exists()) apkFile.length() else 0L
        val apkSha = cachedApkSha256 ?: computeApkSha256(apkFile).also {
            if (it != "UNAVAILABLE_IN_TEST_HOST") cachedApkSha256 = it
        }

        val modelsObj = JSONObject()
        ModelRegistry.allSpecs().forEach { spec ->
            val assetObj = JSONObject()
            spec.sha256ByAsset.forEach { (asset, sha) -> assetObj.put(asset, sha) }
            modelsObj.put(spec.model.id, assetObj)
        }

        return JSONObject().apply {
            put("application_id", BuildConfig.APPLICATION_ID)
            put("version_name", BuildConfig.VERSION_NAME)
            put("version_code", BuildConfig.VERSION_CODE)
            put("build_type", BuildConfig.BUILD_TYPE)
            put("git_commit_sha", BuildConfig.GIT_COMMIT_SHA)
            put("build_time_utc", BuildConfig.BUILD_TIME_UTC)
            put("apk_source_path", apkPath)
            put("apk_sha256", apkSha)
            put("apk_size_bytes", apkSize)
            put("device_manufacturer", Build.MANUFACTURER)
            put("device_model", Build.MODEL)
            put("device_hardware", Build.HARDWARE)
            put("android_release", Build.VERSION.RELEASE)
            put("sdk_int", Build.VERSION.SDK_INT)
            put("supported_abis", JSONArray(Build.SUPPORTED_ABIS.toList()))
            put("model_assets_sha256", modelsObj)
        }.toString(2)
    }

    private fun computeApkSha256(file: File?): String {
        if (file == null || !file.exists() || !file.isFile) return "UNAVAILABLE_IN_TEST_HOST"
        return try {
            val digest = MessageDigest.getInstance("SHA-256")
            file.inputStream().use { input ->
                val buf = ByteArray(64 * 1024)
                while (true) {
                    val n = input.read(buf)
                    if (n <= 0) break
                    digest.update(buf, 0, n)
                }
            }
            digest.digest().joinToString("") { "%02x".format(it) }
        } catch (_: Throwable) {
            "UNAVAILABLE_IN_TEST_HOST"
        }
    }

    fun buildDetectorComparisonCsv(rootDir: File, runs: List<BenchmarkRunEntity>): String {
        val sb = StringBuilder(
            "detector_run_id,run_id,comparison_group_id,model_id,image_sha256,detector_status," +
                "prompt_source,roi_source,roi_confirmation_status,fallback_reason,detector_ms,prompt_gen_ms," +
                "roi_norm,prompt_point_norm,confidence,shared_across_models,seg_to_visible_ms,status\n"
        )
        runs.forEach { r ->
            val detJson = readJsonIfExists(File(File(rootDir, r.runRelativeDir), "detector.json"))
            val fallbackReason = detJson?.optString("fallback_reason", "") ?: ""
            val shared = detJson?.optBoolean("shared_across_models", false) ?: false
            val detStatus = r.detectorStatus.ifBlank {
                detJson?.optString("detector_status", r.promptSource) ?: r.promptSource
            }
            sb.append(
                listOf(
                    r.detectorRunId, r.runId, r.comparisonGroupId, r.modelId, r.imageSha256,
                    detStatus, r.promptSource, r.roiSource, r.roiConfirmationStatus, csvEscape(fallbackReason),
                    fmt2(r.detectorMs), fmt2(r.promptGenerationMs),
                    csvEscape(r.roiNormString), csvEscape(r.promptPointString),
                    String.format(Locale.US, "%.2f", r.detectorConfidence),
                    shared, fmt2(r.segmentToContourVisibleMs), r.status
                ).joinToString(",")
            ).append('\n')
        }
        return sb.toString()
    }

    fun buildFixedPromptComparisonCsv(runs: List<BenchmarkRunEntity>): String {
        val sb = StringBuilder(
            "comparison_group_id,run_id,model_id,model_short,requested_backend,actual_backend," +
                "is_cold_model,image_sha256,roi_source,roi_confirmation_status,roi_norm,prompt_point_norm," +
                "model_init_ms,seg_pre_ms,seg_inf_ms,seg_to_visible_ms,full_e2e_ms,pss_peak_mb,native_heap_peak_mb," +
                "native_private_dirty_peak_mb,mask_area_ratio,largest_component_ratio," +
                "prompt_containment,contour_closure,boundary_roughness,curvature_variation,compactness,boundary_smoothness,status\n"
        )
        runs.filter {
            it.isFixedManualPrompt || it.promptSource == PromptSource.FIXED_MANUAL_PROMPT.name ||
                it.comparisonMode.contains("FIXED", ignoreCase = true)
        }.forEach { r ->
            sb.append(
                listOf(
                    r.comparisonGroupId, r.runId, r.modelId, r.modelShortCode,
                    r.requestedBackend, r.actualBackend, r.isColdModelRun, r.imageSha256,
                    r.roiSource, r.roiConfirmationStatus,
                    csvEscape(r.roiNormString), csvEscape(r.promptPointString),
                    fmt2(r.modelInitMs), fmt2(r.segmentPreprocessMs), fmt2(r.segmentInferenceMs),
                    fmt2(r.segmentToContourVisibleMs), fmt2(r.fullTestE2eMs),
                    fmt2(r.appPssPeakMb), fmt2(r.nativeHeapPeakMb), fmt2(r.nativePrivateDirtyPeakMb),
                    fmt4(r.maskAreaRatio), fmt4(r.largestComponentRatio),
                    r.promptContainment, r.contourClosure,
                    fmt4(r.boundaryRoughness), fmt4(r.curvatureVariation), fmt4(r.compactness), fmt4(r.boundarySmoothness),
                    r.status
                ).joinToString(",")
            ).append('\n')
        }
        return sb.toString()
    }

    fun buildRoiGeometryComparisonCsv(runs: List<BenchmarkRunEntity>): String {
        val sb = StringBuilder(
            "comparison_group_id,run_id,model_id,roi_geometry_mode,image_sha256,roi_norm," +
                "prompt_point_norm,input_res,seg_pre_ms,seg_inf_ms,seg_to_visible_ms,pss_peak_mb," +
                "mask_area_ratio,largest_component_ratio,prompt_containment,contour_closure," +
                "boundary_roughness,curvature_variation,compactness,boundary_smoothness," +
                "reference_iou,reference_dice,reference_boundary_f1,status\n"
        )
        runs.filter {
            it.roiGeometryMode == RoiGeometryMode.C1_STRETCH.id ||
                it.roiGeometryMode == RoiGeometryMode.C2_LETTERBOX.id
        }.forEach { r ->
            sb.append(
                listOf(
                    r.comparisonGroupId, r.runId, r.modelId, r.roiGeometryMode, r.imageSha256,
                    csvEscape(r.roiNormString), csvEscape(r.promptPointString),
                    csvEscape(r.modelInputResolution), fmt2(r.segmentPreprocessMs),
                    fmt2(r.segmentInferenceMs), fmt2(r.segmentToContourVisibleMs),
                    fmt2(r.appPssPeakMb), fmt4(r.maskAreaRatio), fmt4(r.largestComponentRatio),
                    r.promptContainment, r.contourClosure,
                    fmt4(r.boundaryRoughness), fmt4(r.curvatureVariation), fmt4(r.compactness), fmt4(r.boundarySmoothness),
                    r.referenceIou?.let { fmt4(it) } ?: "",
                    r.referenceDice?.let { fmt4(it) } ?: "",
                    r.referenceBoundaryF1?.let { fmt4(it) } ?: "",
                    r.status
                ).joinToString(",")
            ).append('\n')
        }
        return sb.toString()
    }

    fun buildSegmentationQualityCsv(runs: List<BenchmarkRunEntity>): String {
        val sb = StringBuilder(
            "run_id,model_id,comparison_mode,roi_geometry_mode,matrix_category,roi_source,roi_confirmation_status," +
                "image_sha256,mask_sha256,mask_area_ratio,largest_component_ratio,prompt_containment," +
                "contour_closure,boundary_roughness,curvature_variation,compactness,boundary_smoothness," +
                "contour_points,reference_iou,reference_dice,reference_boundary_f1,has_real_reference_mask,status\n"
        )
        runs.forEach { r ->
            val hasRef = r.referenceIou != null && r.referenceDice != null
            sb.append(
                listOf(
                    r.runId, r.modelId, r.comparisonMode, r.roiGeometryMode,
                    csvEscape(r.matrixCategory), r.roiSource, r.roiConfirmationStatus,
                    r.imageSha256, r.maskSha256,
                    fmt4(r.maskAreaRatio), fmt4(r.largestComponentRatio),
                    r.promptContainment, r.contourClosure,
                    fmt4(r.boundaryRoughness), fmt4(r.curvatureVariation), fmt4(r.compactness), fmt4(r.boundarySmoothness),
                    r.contourPointCount,
                    r.referenceIou?.let { fmt4(it) } ?: "",
                    r.referenceDice?.let { fmt4(it) } ?: "",
                    r.referenceBoundaryF1?.let { fmt4(it) } ?: "",
                    hasRef, r.status
                ).joinToString(",")
            ).append('\n')
        }
        return sb.toString()
    }

    fun buildTestMatrixCsv(rootDir: File, runs: List<BenchmarkRunEntity>): String {
        val sb = StringBuilder(
            "slot_id,category,image_source_type,image_display_name,image_sha256,image_w,image_h," +
                "has_reference_mask,roi_verified_by_user,roi_confirmation_status,roi_source," +
                "control_roi_norm,control_point_norm,matrix_admission_verdict,fixed_runs_recorded,auto_runs_recorded\n"
        )
        val readiness = readJsonIfExists(File(rootDir, "test_matrix_readiness.json"))
        val verdictTag = readiness?.optString("verdict_tag", "UNVERIFIED") ?: "UNVERIFIED"
        val matrixFile = File(rootDir, "test_matrix_slots.json")
        if (matrixFile.exists()) {
            try {
                val arr = JSONArray(matrixFile.readText())
                for (i in 0 until arr.length()) {
                    val o = arr.getJSONObject(i)
                    val sha = o.optString("image_sha256", "")
                    val cat = o.optString("category", "")
                    val matching = runs.filter { it.imageSha256 == sha && (it.matrixCategory == cat || sha.isNotBlank()) }
                    val fixedCount = matching.count { it.isFixedManualPrompt }
                    val autoCount = matching.count { !it.isFixedManualPrompt }
                    sb.append(
                        listOf(
                            o.optString("slot_id"),
                            cat,
                            o.optString("image_source_type"),
                            csvEscape(o.optString("image_display_name")),
                            sha,
                            o.optInt("image_w"),
                            o.optInt("image_h"),
                            o.optBoolean("has_reference_mask"),
                            o.optBoolean("roi_verified_by_user", false),
                            o.optString("roi_confirmation_status", "ROI_UNVERIFIED"),
                            o.optString("roi_source", "DEFAULT_UNVERIFIED_ROI"),
                            csvEscape(o.optString("control_roi_norm")),
                            csvEscape(o.optString("control_point_norm")),
                            verdictTag,
                            fixedCount,
                            autoCount
                        ).joinToString(",")
                    ).append('\n')
                }
            } catch (_: Throwable) {
            }
        }
        return sb.toString()
    }

    fun buildModelReleaseReportJson(
        exportedAtIso: String,
        runs: List<BenchmarkRunEntity>,
        nativeAuditsByRun: Map<String, JSONObject>,
        ledgerSummaryJson: JSONObject? = null
    ): String {
        val byModel = runs.groupBy { it.modelId }
        val modelSummaries = JSONArray()
        byModel.forEach { (modelId, list) ->
            val releasedRuns = list.filter { r ->
                nativeAuditsByRun[r.runId]?.optBoolean("release_called", false) == true || r.modelReleaseMs > 0.0
            }
            val avgReleaseMs = if (releasedRuns.isEmpty()) 0.0 else releasedRuns.map { it.modelReleaseMs }.average()
            val netPssDeltas = releasedRuns.filter { it.appPssAfterReleaseMb > 0.0 && it.appPssBeforeLoadMb > 0.0 }
                .map { it.appPssAfterReleaseMb - it.appPssBeforeLoadMb }
            val avgNetPssDelta = if (netPssDeltas.isEmpty()) 0.0 else netPssDeltas.average()
            val allSessionNull = releasedRuns.all { r ->
                nativeAuditsByRun[r.runId]?.optBoolean("session_null_after_release", false) == true
            }
            val latestAudit = list.lastOrNull()?.let { nativeAuditsByRun[it.runId] }
            modelSummaries.put(JSONObject().apply {
                put("model_id", modelId)
                put("total_runs", list.size)
                put("release_invocations", releasedRuns.size)
                put("avg_release_ms", avgReleaseMs)
                put("avg_net_pss_delta_after_release_mb", avgNetPssDelta)
                put("all_released_sessions_null", releasedRuns.isNotEmpty() && allSessionNull)
                put("latest_session_lifecycle_id", list.lastOrNull()?.modelSessionLifecycleId ?: "NONE")
                put("latest_ledger_sessions_alive", latestAudit?.optInt("ledger_sessions_alive", list.lastOrNull()?.ledgerSessionsAlive ?: 0) ?: 0)
            })
        }

        val perRunArr = JSONArray()
        runs.forEach { r ->
            val audit = nativeAuditsByRun[r.runId]
            perRunArr.put(JSONObject().apply {
                put("run_id", r.runId)
                put("model_id", r.modelId)
                put("model_session_lifecycle_id", r.modelSessionLifecycleId)
                put("stability_session_id", r.stabilitySessionId)
                put("is_cold_model_run", r.isColdModelRun)
                put("status", r.status)
                put("post_error_model_state", r.postErrorModelState)
                put("pss_before_load_mb", r.appPssBeforeLoadMb)
                put("pss_after_load_mb", r.appPssAfterLoadMb)
                put("pss_peak_mb", r.appPssPeakMb)
                put("pss_after_release_mb", r.appPssAfterReleaseMb)
                put("model_release_ms", r.modelReleaseMs)
                put("release_called", audit?.optBoolean("release_called", r.modelReleaseMs > 0.0) ?: (r.modelReleaseMs > 0.0))
                put("release_success", audit?.optBoolean("release_success", r.modelReleaseMs > 0.0) ?: (r.modelReleaseMs > 0.0))
                put("session_null_after_release", audit?.optBoolean("session_null_after_release", false) ?: false)
                put("ledger_sessions_created_total", audit?.optInt("ledger_sessions_created_total", 0) ?: 0)
                put("ledger_sessions_closed_total", audit?.optInt("ledger_sessions_closed_total", 0) ?: 0)
                put("ledger_sessions_alive", audit?.optInt("ledger_sessions_alive", r.ledgerSessionsAlive) ?: r.ledgerSessionsAlive)
            })
        }

        return JSONObject().apply {
            put("exported_at_utc", exportedAtIso)
            put("total_runs", runs.size)
            if (ledgerSummaryJson != null) {
                put("cross_run_ledger_summary", ledgerSummaryJson)
            }
            put("model_release_summaries", modelSummaries)
            put("runs", perRunArr)
        }.toString(2)
    }

    fun buildRawCsv(runs: List<BenchmarkRunEntity>): String {
        val sb = StringBuilder()
        sb.append(
            "run_id,created_at_ms,model_id,model_short,test_mode,comparison_mode,comparison_group_id," +
                "matrix_admission_status,roi_geometry_mode,matrix_category,is_cold_model,fixed_prompt,requested_backend,actual_backend," +
                "fallback,status,post_error_state,error_message,image_sha256,mask_sha256,image_w,image_h," +
                "input_res,threads,detector_run_id,detector_status,prompt_source,roi_source,roi_confirmation_status,roi_norm,prompt_point_norm," +
                "model_session_lifecycle_id,stability_session_id,ledger_sessions_alive," +
                "model_init_ms,decode_ms,detector_ms,prompt_gen_ms,seg_pre_ms,seg_inf_ms,enc_exec_ms," +
                "enc_read_ms,dec_exec_ms,dec_read_ms,mask_post_ms,contour_ms,ui_draw_ms,seg_to_visible_ms," +
                "full_e2e_ms,release_ms,java_heap_peak_mb,native_heap_peak_mb,pss_peak_mb," +
                "native_private_dirty_peak_mb,total_private_dirty_peak_mb,battery_pct,battery_temp_c,thermal," +
                "contour_pts,mask_area_ratio,largest_component_ratio,prompt_containment,contour_closure," +
                "boundary_roughness,curvature_variation,compactness,boundary_smoothness,reference_iou,reference_dice,reference_boundary_f1\n"
        )
        runs.forEach { r ->
            sb.append(
                listOf(
                    r.runId, r.createdAtEpochMs, r.modelId, r.modelShortCode, r.testMode,
                    r.comparisonMode, r.comparisonGroupId, r.matrixAdmissionStatus,
                    r.roiGeometryMode, csvEscape(r.matrixCategory),
                    r.isColdModelRun, r.isFixedManualPrompt, r.requestedBackend, r.actualBackend,
                    r.fallbackOccurred, r.status, r.postErrorModelState, csvEscape(r.errorMessage ?: ""),
                    r.imageSha256, r.maskSha256, r.imageWidth, r.imageHeight,
                    csvEscape(r.modelInputResolution), csvEscape(r.threadConfig),
                    r.detectorRunId, r.detectorStatus, r.promptSource, r.roiSource, r.roiConfirmationStatus,
                    csvEscape(r.roiNormString), csvEscape(r.promptPointString),
                    r.modelSessionLifecycleId, r.stabilitySessionId, r.ledgerSessionsAlive,
                    fmt2(r.modelInitMs), fmt2(r.preprocessDecodeMs), fmt2(r.detectorMs),
                    fmt2(r.promptGenerationMs), fmt2(r.segmentPreprocessMs), fmt2(r.segmentInferenceMs),
                    r.encoderExecMs?.let { fmt2(it) } ?: "",
                    r.encoderOutputReadMs?.let { fmt2(it) } ?: "",
                    r.decoderExecMs?.let { fmt2(it) } ?: "",
                    r.decoderOutputReadMs?.let { fmt2(it) } ?: "",
                    fmt2(r.maskPostprocessMs), fmt2(r.contourGenerationMs), fmt2(r.uiFirstFrameDrawMs),
                    fmt2(r.segmentToContourVisibleMs), fmt2(r.fullTestE2eMs), fmt2(r.modelReleaseMs),
                    fmt2(r.javaHeapPeakMb), fmt2(r.nativeHeapPeakMb), fmt2(r.appPssPeakMb),
                    fmt2(r.nativePrivateDirtyPeakMb), fmt2(r.totalPrivateDirtyPeakMb),
                    r.batteryLevelPct, r.batteryTempCelsius, r.thermalStatus,
                    r.contourPointCount, fmt4(r.maskAreaRatio), fmt4(r.largestComponentRatio),
                    r.promptContainment, r.contourClosure,
                    fmt4(r.boundaryRoughness), fmt4(r.curvatureVariation), fmt4(r.compactness), fmt4(r.boundarySmoothness),
                    r.referenceIou?.let { fmt4(it) } ?: "",
                    r.referenceDice?.let { fmt4(it) } ?: "",
                    r.referenceBoundaryF1?.let { fmt4(it) } ?: ""
                ).joinToString(",")
            ).append('\n')
        }
        return sb.toString()
    }

    fun buildSummaryCsv(summaries: List<ModelAggregateStats>): String {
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

    private fun readJsonIfExists(file: File): JSONObject? {
        if (!file.exists()) return null
        return try {
            JSONObject(file.readText())
        } catch (_: Throwable) {
            null
        }
    }

    fun csvEscape(value: String): String {
        val clean = value.replace("\n", " ").replace("\r", " ")
        return if (clean.contains(',') || clean.contains('"')) {
            "\"${clean.replace("\"", "\"\"")}\""
        } else clean
    }

    fun fmt2(v: Double): String = String.format(Locale.US, "%.2f", v)

    fun fmt4(v: Double): String = String.format(Locale.US, "%.4f", v)
}
