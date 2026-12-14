package com.example.ui

import android.app.Application
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.RectF
import android.net.Uri
import android.os.SystemClock
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.example.R
import com.example.benchmark.core.BenchmarkOrchestrator
import com.example.benchmark.core.BenchmarkRunArtifacts
import com.example.benchmark.core.CandidateModel
import com.example.benchmark.core.ComparisonProtocol
import com.example.benchmark.core.ConfirmedRoiPrompt
import com.example.benchmark.core.ContourPoint
import com.example.benchmark.core.ImageLoaderHelper
import com.example.benchmark.core.InferenceBackend
import com.example.benchmark.core.LoadedImageInput
import com.example.benchmark.core.MatrixAdmissionEvaluator
import com.example.benchmark.core.MatrixAdmissionStatus
import com.example.benchmark.core.MatrixReadinessReport
import com.example.benchmark.core.MatrixSlotItem
import com.example.benchmark.core.ReferenceMaskInput
import com.example.benchmark.core.RoiGeometryMode
import com.example.benchmark.core.RunStatus
import com.example.benchmark.core.TelemetryMonitor
import com.example.benchmark.core.TestImageCategory
import com.example.benchmark.core.TestMode
import com.example.contour.ContourEngine
import com.example.data.BenchmarkDatabase
import com.example.data.BenchmarkRepository
import com.example.data.BenchmarkRunEntity
import com.example.data.ModelAggregateStats
import com.example.detector.FishDetectorEngine
import com.example.evidence.EvidenceDiskStore
import com.example.mask.MaskProcessor
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.map
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import org.json.JSONObject
import java.io.File
import java.util.Locale
import java.util.UUID

enum class MaskDisplayTab(val label: String) {
    OVERLAY("轮廓叠加"),
    PROCESSED_MASK("二值 Mask"),
    RAW_MASK("原始概率 Mask"),
    CONTOUR_VECTOR("纯矢量轮廓")
}

data class ActiveDisplayResult(
    val runId: String,
    val runRelativeDir: String,
    val model: CandidateModel,
    val status: RunStatus,
    val errorMessage: String?,
    val t00StartRealtimeNs: Long,
    val segStartToPreDrawMs: Double,
    val e2eToPreDrawMs: Double,
    val contourReadyRealtimeNs: Long,
    val drawMeasured: Boolean,
    val overlayBitmap: Bitmap?,
    val processedMaskBitmap: Bitmap?,
    val originalMaskBitmap: Bitmap?,
    val contourNormalized: List<ContourPoint>,
    val latestEntity: BenchmarkRunEntity
)

data class BenchmarkUiState(
    val currentImage: LoadedImageInput? = null,
    val batchImages: List<LoadedImageInput> = emptyList(),
    val selectedModel: CandidateModel = CandidateModel.MODEL_A_MAGICTOUCH,
    val loadedModel: CandidateModel? = null,
    val testMode: TestMode = TestMode.SINGLE,
    val comparisonProtocol: ComparisonProtocol = ComparisonProtocol.FIXED_PROMPT_CONTROL,
    val roiGeometryMode: RoiGeometryMode = RoiGeometryMode.C1_STRETCH,
    val continuousCount: Int = 20,
    val requestedBackend: InferenceBackend = InferenceBackend.CPU,
    val cpuThreads: Int = 4,
    val fixedManualPromptEnabled: Boolean = true,
    val manualPointNorm: Pair<Float, Float>? = Pair(0.50f, 0.50f),
    val manualRoiNorm: RectF? = RectF(0.14f, 0.22f, 0.86f, 0.78f),
    val manualRoiVerified: Boolean = false,
    val manualRoiSource: String = "DEFAULT_UNVERIFIED_ROI",
    val confirmedPromptsBySha: Map<String, ConfirmedRoiPrompt> = emptyMap(),
    val matrixSlots: List<MatrixSlotItem> = defaultMatrixSlots(),
    val matrixReadiness: MatrixReadinessReport = MatrixAdmissionEvaluator.evaluate(defaultMatrixSlots()),
    val editingMatrixSlotId: String? = null,
    val isRunning: Boolean = false,
    val progressText: String? = null,
    val activeDisplayTab: MaskDisplayTab = MaskDisplayTab.OVERLAY,
    val activeResult: ActiveDisplayResult? = null,
    val statusBanner: String? = null,
    val showRegistrySheet: Boolean = false,
    val showMatrixSheet: Boolean = false,
    val showClearConfirmDialog: Boolean = false,
    val isExporting: Boolean = false
) {
    companion object {
        fun defaultMatrixSlots(): List<MatrixSlotItem> {
            val out = mutableListOf<MatrixSlotItem>()
            TestImageCategory.entries.forEach { cat ->
                out.add(MatrixSlotItem(slotId = "${cat.id}_1", category = cat))
                out.add(MatrixSlotItem(slotId = "${cat.id}_2", category = cat))
            }
            return out
        }
    }
}

class BenchmarkViewModel(application: Application) : AndroidViewModel(application) {

    private val telemetry = TelemetryMonitor(application)
    private val imageLoader = ImageLoaderHelper(application)
    private val detectorEngine = FishDetectorEngine()
    private val maskProcessor = MaskProcessor()
    private val contourEngine = ContourEngine()
    private val diskStore = EvidenceDiskStore(application)
    private val database = BenchmarkDatabase.getInstance(application)
    private val repository = BenchmarkRepository(database.benchmarkDao(), diskStore)
    private val orchestrator = BenchmarkOrchestrator(
        context = application,
        telemetry = telemetry,
        detectorEngine = detectorEngine,
        maskProcessor = maskProcessor,
        contourEngine = contourEngine,
        diskStore = diskStore
    )

    private val _uiState = MutableStateFlow(BenchmarkUiState())
    val uiState: StateFlow<BenchmarkUiState> = _uiState.asStateFlow()

    val historyRuns: StateFlow<List<BenchmarkRunEntity>> = repository.allRuns
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000), emptyList())

    val summaryStats: StateFlow<List<ModelAggregateStats>> = repository.allRuns
        .map { EvidenceDiskStore.computeSummaries(it) }
        .stateIn(viewModelScope, SharingStarted.WhileSubscribed(5000), emptyList())

    private var activeJob: Job? = null
    private var lastSavedRun: Pair<String, String>? = null

    fun selectSingleImageUri(uri: Uri) {
        viewModelScope.launch {
            try {
                val loaded = imageLoader.loadFromUri(uri)
                applyCurrentImageWithPromptState(
                    loaded = loaded,
                    banner = "已加载图片: ${loaded.displayName} (${loaded.width}×${loaded.height})"
                )
            } catch (t: Throwable) {
                _uiState.update { it.copy(statusBanner = "图片加载失败: ${t.message}") }
            }
        }
    }

    fun selectBatchImageUris(uris: List<Uri>) {
        if (uris.isEmpty()) return
        viewModelScope.launch {
            try {
                _uiState.update { it.copy(progressText = "正在解码批量图片 (${uris.size}张)...") }
                val loadedList = uris.map { imageLoader.loadFromUri(it) }
                val first = loadedList.first()
                _uiState.update { cur ->
                    val prompt = promptStateForImage(cur, first)
                    cur.copy(
                        batchImages = loadedList,
                        currentImage = first,
                        manualRoiNorm = prompt.roiNorm,
                        manualPointNorm = prompt.promptPointNorm,
                        manualRoiVerified = prompt.roiVerifiedByUser,
                        manualRoiSource = prompt.roiSource,
                        testMode = TestMode.BATCH,
                        progressText = null,
                        statusBanner = "已载入批量队列 ${loadedList.size} 张照片"
                    )
                }
            } catch (t: Throwable) {
                _uiState.update {
                    it.copy(progressText = null, statusBanner = "批量选图失败: ${t.message}")
                }
            }
        }
    }

    fun assignMatrixSlotUri(slotId: String, uri: Uri) {
        viewModelScope.launch {
            try {
                val loaded = imageLoader.loadFromUri(uri)
                val curSlots = _uiState.value.matrixSlots
                val duplicateSlot = curSlots.firstOrNull {
                    it.slotId != slotId && it.image?.sha256 == loaded.sha256
                }
                if (duplicateSlot != null) {
                    _uiState.update {
                        it.copy(
                            statusBanner = "拒绝指派：${loaded.displayName} 与槽位 ${duplicateSlot.slotId} 的 SHA-256 重复，禁止同一图片冒充不同样本"
                        )
                    }
                    return@launch
                }

                val savedPrompt = _uiState.value.confirmedPromptsBySha[loaded.sha256]
                val updated = curSlots.map { slot ->
                    if (slot.slotId == slotId) {
                        slot.copy(
                            image = loaded,
                            imageSourceType = "CUSTOM_GALLERY",
                            controlRoiNorm = savedPrompt?.roiNorm ?: RectF(0.14f, 0.22f, 0.86f, 0.78f),
                            controlPointNorm = savedPrompt?.promptPointNorm ?: Pair(0.50f, 0.50f),
                            roiVerifiedByUser = savedPrompt?.roiVerifiedByUser ?: false,
                            roiConfirmationStatus = savedPrompt?.roiConfirmationStatus ?: "ROI_UNVERIFIED",
                            roiSource = savedPrompt?.roiSource ?: "DEFAULT_UNVERIFIED_ROI"
                        )
                    } else slot
                }
                val readiness = MatrixAdmissionEvaluator.evaluate(updated)
                repository.saveMatrixMetadata(updated)
                _uiState.update { cur ->
                    val prompt = promptStateForImage(cur, loaded)
                    cur.copy(
                        matrixSlots = updated,
                        matrixReadiness = readiness,
                        currentImage = loaded,
                        manualRoiNorm = prompt.roiNorm,
                        manualPointNorm = prompt.promptPointNorm,
                        manualRoiVerified = prompt.roiVerifiedByUser,
                        manualRoiSource = prompt.roiSource,
                        statusBanner = "已指派矩阵槽位 $slotId: ${loaded.displayName} (${readiness.admissionStatus.label})"
                    )
                }
            } catch (t: Throwable) {
                _uiState.update { it.copy(statusBanner = "矩阵选图失败: ${t.message}") }
            }
        }
    }

    fun assignBatchUrisToMatrix(uris: List<Uri>) {
        if (uris.isEmpty()) return
        viewModelScope.launch {
            try {
                val loadedList = uris.map { imageLoader.loadFromUri(it) }
                val curSlots = _uiState.value.matrixSlots.toMutableList()
                val seenShas = HashSet<String>()
                var assignedCount = 0
                var skippedDuplicates = 0
                val prompts = _uiState.value.confirmedPromptsBySha

                loadedList.forEach { img ->
                    if (!seenShas.add(img.sha256)) {
                        skippedDuplicates++
                    } else if (assignedCount < curSlots.size) {
                        val savedPrompt = prompts[img.sha256]
                        curSlots[assignedCount] = curSlots[assignedCount].copy(
                            image = img,
                            imageSourceType = "CUSTOM_GALLERY",
                            controlRoiNorm = savedPrompt?.roiNorm ?: RectF(0.14f, 0.22f, 0.86f, 0.78f),
                            controlPointNorm = savedPrompt?.promptPointNorm ?: Pair(0.50f, 0.50f),
                            roiVerifiedByUser = savedPrompt?.roiVerifiedByUser ?: false,
                            roiConfirmationStatus = savedPrompt?.roiConfirmationStatus ?: "ROI_UNVERIFIED",
                            roiSource = savedPrompt?.roiSource ?: "DEFAULT_UNVERIFIED_ROI"
                        )
                        assignedCount++
                    }
                }
                val readiness = MatrixAdmissionEvaluator.evaluate(curSlots)
                repository.saveMatrixMetadata(curSlots)
                _uiState.update { cur ->
                    val first = loadedList.first()
                    val prompt = promptStateForImage(cur, first)
                    cur.copy(
                        matrixSlots = curSlots,
                        matrixReadiness = readiness,
                        currentImage = first,
                        manualRoiNorm = prompt.roiNorm,
                        manualPointNorm = prompt.promptPointNorm,
                        manualRoiVerified = prompt.roiVerifiedByUser,
                        manualRoiSource = prompt.roiSource,
                        statusBanner = if (skippedDuplicates > 0) {
                            "已填充 $assignedCount 个独特槽位 (${readiness.admissionStatus.label})，跳过 $skippedDuplicates 张重复 SHA 图片"
                        } else {
                            "已填充 $assignedCount/${curSlots.size} 个测试矩阵槽位 (${readiness.admissionStatus.label})"
                        }
                    )
                }
            } catch (t: Throwable) {
                _uiState.update { it.copy(statusBanner = "矩阵批量填充失败: ${t.message}") }
            }
        }
    }

    /**
     * Seeds only the 2 genuinely distinct bundled samples (bass & carp) into 2 unique slots.
     * Never duplicates SHAs across 10 slots, resulting in PARTIAL_MATRIX (2/10) with ROI_UNVERIFIED until user confirms.
     */
    fun seedSampleMatrixSlots() {
        viewModelScope.launch {
            try {
                val bass = imageLoader.loadFromDrawableRes(R.drawable.img_sample_fish_bass, "sample_bass_deck.jpg")
                val carp = imageLoader.loadFromDrawableRes(R.drawable.img_sample_fish_carp, "sample_carp_handheld.jpg")
                val prompts = _uiState.value.confirmedPromptsBySha
                val updated = BenchmarkUiState.defaultMatrixSlots().mapIndexed { idx, slot ->
                    when (idx) {
                        0 -> {
                            val sp = prompts[bass.sha256]
                            slot.copy(
                                image = bass,
                                imageSourceType = "BUNDLED_SAMPLE",
                                controlRoiNorm = sp?.roiNorm ?: RectF(0.14f, 0.22f, 0.86f, 0.78f),
                                controlPointNorm = sp?.promptPointNorm ?: Pair(0.50f, 0.50f),
                                roiVerifiedByUser = sp?.roiVerifiedByUser ?: false,
                                roiConfirmationStatus = sp?.roiConfirmationStatus ?: "ROI_UNVERIFIED",
                                roiSource = sp?.roiSource ?: "DEFAULT_UNVERIFIED_ROI"
                            )
                        }
                        2 -> {
                            val sp = prompts[carp.sha256]
                            slot.copy(
                                image = carp,
                                imageSourceType = "BUNDLED_SAMPLE",
                                controlRoiNorm = sp?.roiNorm ?: RectF(0.14f, 0.22f, 0.86f, 0.78f),
                                controlPointNorm = sp?.promptPointNorm ?: Pair(0.50f, 0.50f),
                                roiVerifiedByUser = sp?.roiVerifiedByUser ?: false,
                                roiConfirmationStatus = sp?.roiConfirmationStatus ?: "ROI_UNVERIFIED",
                                roiSource = sp?.roiSource ?: "DEFAULT_UNVERIFIED_ROI"
                            )
                        }
                        else -> slot
                    }
                }
                val readiness = MatrixAdmissionEvaluator.evaluate(updated)
                repository.saveMatrixMetadata(updated)
                _uiState.update { cur ->
                    val prompt = promptStateForImage(cur, bass)
                    cur.copy(
                        matrixSlots = updated,
                        matrixReadiness = readiness,
                        currentImage = bass,
                        manualRoiNorm = prompt.roiNorm,
                        manualPointNorm = prompt.promptPointNorm,
                        manualRoiVerified = prompt.roiVerifiedByUser,
                        manualRoiSource = prompt.roiSource,
                        statusBanner = "已指派 2 张唯一内置示例 (${readiness.admissionStatus.label} 2/10)，禁止重复 SHA 冒充 10/10"
                    )
                }
            } catch (t: Throwable) {
                _uiState.update { it.copy(statusBanner = "矩阵示例填充失败: ${t.message}") }
            }
        }
    }

    fun loadSampleImage(isCarp: Boolean) {
        viewModelScope.launch {
            try {
                val resId = if (isCarp) R.drawable.img_sample_fish_carp else R.drawable.img_sample_fish_bass
                val label = if (isCarp) "sample_carp_handheld.jpg" else "sample_bass_deck.jpg"
                val loaded = imageLoader.loadFromDrawableRes(resId, label)
                applyCurrentImageWithPromptState(
                    loaded = loaded,
                    banner = "已加载内置示例: $label (${loaded.width}×${loaded.height})"
                )
            } catch (t: Throwable) {
                _uiState.update { it.copy(statusBanner = "示例图加载失败: ${t.message}") }
            }
        }
    }

    fun selectModel(model: CandidateModel) {
        _uiState.update { it.copy(selectedModel = model) }
    }

    fun selectTestMode(mode: TestMode) {
        _uiState.update { it.copy(testMode = mode) }
    }

    fun selectComparisonProtocol(protocol: ComparisonProtocol) {
        val isFixed = protocol == ComparisonProtocol.FIXED_PROMPT_CONTROL
        _uiState.update {
            it.copy(
                comparisonProtocol = protocol,
                fixedManualPromptEnabled = isFixed,
                manualPointNorm = if (isFixed) it.manualPointNorm ?: Pair(0.50f, 0.50f) else it.manualPointNorm,
                manualRoiNorm = if (isFixed) it.manualRoiNorm ?: RectF(0.14f, 0.22f, 0.86f, 0.78f) else it.manualRoiNorm
            )
        }
    }

    fun selectRoiGeometryMode(mode: RoiGeometryMode) {
        _uiState.update { it.copy(roiGeometryMode = mode) }
    }

    fun updateContinuousCount(count: Int) {
        _uiState.update { it.copy(continuousCount = count.coerceIn(3, 30)) }
    }

    fun selectBackend(backend: InferenceBackend) {
        _uiState.update { it.copy(requestedBackend = backend) }
    }

    fun updateCpuThreads(threads: Int) {
        _uiState.update { it.copy(cpuThreads = threads.coerceIn(1, 8)) }
    }

    fun toggleFixedManualPrompt(enabled: Boolean) {
        selectComparisonProtocol(
            if (enabled) ComparisonProtocol.FIXED_PROMPT_CONTROL else ComparisonProtocol.AUTO_DETECT_END_TO_END
        )
    }

    fun setManualPoint(xNorm: Float, yNorm: Float) {
        _uiState.update {
            it.copy(
                comparisonProtocol = ComparisonProtocol.FIXED_PROMPT_CONTROL,
                fixedManualPromptEnabled = true,
                manualPointNorm = Pair(xNorm.coerceIn(0.02f, 0.98f), yNorm.coerceIn(0.02f, 0.98f)),
                manualRoiVerified = false,
                manualRoiSource = "CUSTOM_UNVERIFIED_ROI"
            )
        }
    }

    fun setManualRoi(roiNorm: RectF?) {
        _uiState.update {
            it.copy(
                comparisonProtocol = ComparisonProtocol.FIXED_PROMPT_CONTROL,
                fixedManualPromptEnabled = true,
                manualRoiNorm = roiNorm,
                manualPointNorm = if (roiNorm != null) Pair(roiNorm.centerX(), roiNorm.centerY()) else it.manualPointNorm,
                manualRoiVerified = false,
                manualRoiSource = "CUSTOM_UNVERIFIED_ROI"
            )
        }
    }

    fun confirmCurrentImageRoi() {
        val state = _uiState.value
        val img = state.currentImage ?: return
        val roi = state.manualRoiNorm ?: RectF(0.14f, 0.22f, 0.86f, 0.78f)
        val pt = state.manualPointNorm ?: Pair(roi.centerX(), roi.centerY())
        val confirmed = ConfirmedRoiPrompt(
            imageSha256 = img.sha256,
            roiNorm = RectF(roi),
            promptPointNorm = pt,
            roiVerifiedByUser = true,
            roiSource = "USER_MANUAL_CONFIRMED",
            roiConfirmationStatus = "ROI_CONFIRMED"
        )
        val updatedPrompts = state.confirmedPromptsBySha + (img.sha256 to confirmed)
        val updatedSlots = state.matrixSlots.map { slot ->
            if (slot.image?.sha256 == img.sha256) {
                slot.copy(
                    controlRoiNorm = RectF(roi),
                    controlPointNorm = pt,
                    roiVerifiedByUser = true,
                    roiConfirmationStatus = "ROI_CONFIRMED",
                    roiSource = "USER_MANUAL_CONFIRMED"
                )
            } else slot
        }
        val readiness = MatrixAdmissionEvaluator.evaluate(updatedSlots)
        viewModelScope.launch { repository.saveMatrixMetadata(updatedSlots) }
        _uiState.update {
            it.copy(
                manualRoiNorm = RectF(roi),
                manualPointNorm = pt,
                manualRoiVerified = true,
                manualRoiSource = "USER_MANUAL_CONFIRMED",
                confirmedPromptsBySha = updatedPrompts,
                matrixSlots = updatedSlots,
                matrixReadiness = readiness,
                statusBanner = "已确认图片 ${img.displayName} 的 ROI 与提示点 (ROI_CONFIRMED，三模型共享)"
            )
        }
    }

    fun openMatrixSlotRoiEditor(slotId: String?) {
        _uiState.update { it.copy(editingMatrixSlotId = slotId) }
    }

    fun updateAndConfirmMatrixSlotRoi(slotId: String, roiNorm: RectF, pointNorm: Pair<Float, Float>) {
        val state = _uiState.value
        val targetSlot = state.matrixSlots.firstOrNull { it.slotId == slotId } ?: return
        val sha = targetSlot.image?.sha256
        val updatedSlots = state.matrixSlots.map { slot ->
            if (slot.slotId == slotId) {
                slot.copy(
                    controlRoiNorm = RectF(roiNorm),
                    controlPointNorm = pointNorm,
                    roiVerifiedByUser = true,
                    roiConfirmationStatus = "ROI_CONFIRMED",
                    roiSource = "USER_MANUAL_CONFIRMED"
                )
            } else slot
        }
        val updatedPrompts = if (sha != null) {
            state.confirmedPromptsBySha + (
                sha to ConfirmedRoiPrompt(
                    imageSha256 = sha,
                    roiNorm = RectF(roiNorm),
                    promptPointNorm = pointNorm,
                    roiVerifiedByUser = true,
                    roiSource = "USER_MANUAL_CONFIRMED",
                    roiConfirmationStatus = "ROI_CONFIRMED"
                )
            )
        } else state.confirmedPromptsBySha
        val readiness = MatrixAdmissionEvaluator.evaluate(updatedSlots)
        viewModelScope.launch { repository.saveMatrixMetadata(updatedSlots) }
        _uiState.update { cur ->
            val syncCurrent = cur.currentImage?.sha256 == sha
            cur.copy(
                matrixSlots = updatedSlots,
                matrixReadiness = readiness,
                confirmedPromptsBySha = updatedPrompts,
                editingMatrixSlotId = null,
                manualRoiNorm = if (syncCurrent) RectF(roiNorm) else cur.manualRoiNorm,
                manualPointNorm = if (syncCurrent) pointNorm else cur.manualPointNorm,
                manualRoiVerified = if (syncCurrent) true else cur.manualRoiVerified,
                manualRoiSource = if (syncCurrent) "USER_MANUAL_CONFIRMED" else cur.manualRoiSource,
                statusBanner = "已保存并确认槽位 $slotId 的 ROI (ROI_CONFIRMED)"
            )
        }
    }

    fun selectDisplayTab(tab: MaskDisplayTab) {
        _uiState.update { it.copy(activeDisplayTab = tab) }
    }

    fun setRegistrySheetVisible(visible: Boolean) {
        _uiState.update { it.copy(showRegistrySheet = visible) }
    }

    fun setMatrixSheetVisible(visible: Boolean) {
        _uiState.update { it.copy(showMatrixSheet = visible) }
    }

    fun setClearDialogVisible(visible: Boolean) {
        _uiState.update { it.copy(showClearConfirmDialog = visible) }
    }

    fun dismissStatusBanner() {
        _uiState.update { it.copy(statusBanner = null) }
    }

    fun releaseLoadedModel() {
        if (_uiState.value.isRunning) return
        viewModelScope.launch {
            val (releaseMs, sample) = orchestrator.releaseActiveModel(releasedRunId = "MANUAL_RELEASE")
            if (sample != null) {
                lastSavedRun?.let { (runId, relDir) ->
                    repository.recordModelRelease(runId, relDir, releaseMs, sample, orchestrator.getLedgerSnapshot())
                }
            }
            _uiState.update {
                it.copy(
                    loadedModel = orchestrator.loadedModel(),
                    statusBanner = "已释放模型资源 (${String.format(Locale.US, "%.1f", releaseMs)} ms)"
                )
            }
        }
    }

    fun startBenchmark() {
        val state = _uiState.value
        if (state.isRunning) return

        val currentImg = state.currentImage
        val needsImage = state.testMode != TestMode.TEST_MATRIX
        if (needsImage && currentImg == null) {
            _uiState.update { it.copy(statusBanner = "请先从相册选择鱼获照片或加载示例图") }
            return
        }

        if (state.testMode == TestMode.TEST_MATRIX) {
            val readiness = MatrixAdmissionEvaluator.evaluate(state.matrixSlots)
            if (readiness.admissionStatus == MatrixAdmissionStatus.EMPTY_FORBIDDEN ||
                readiness.admissionStatus == MatrixAdmissionStatus.DUPLICATE_SHA_FORBIDDEN
            ) {
                _uiState.update {
                    it.copy(
                        matrixReadiness = readiness,
                        showMatrixSheet = true,
                        statusBanner = readiness.blockingReason ?: "测试矩阵未通过准入校验"
                    )
                }
                return
            }
        }

        activeJob = viewModelScope.launch {
            _uiState.update {
                it.copy(
                    isRunning = true,
                    progressText = "准备执行 ${state.testMode.label}...",
                    statusBanner = null
                )
            }

            try {
                when (state.testMode) {
                    TestMode.FAIR_ABC_SUITE -> runFairAbcSuite(state, currentImg!!)
                    TestMode.MEMORY_STABILITY -> runMemoryStabilitySuite(state, currentImg!!)
                    TestMode.ROI_GEOMETRY_AB -> runRoiGeometryComparison(state, currentImg!!)
                    TestMode.TEST_MATRIX -> runTestMatrixSuite(state)
                    TestMode.CONTINUOUS -> runSingleModelSequence(state, List(state.continuousCount) { currentImg!! })
                    TestMode.BATCH -> {
                        val imgs = if (state.batchImages.isNotEmpty()) state.batchImages else listOf(currentImg!!)
                        runSingleModelSequence(state, imgs)
                    }
                    else -> runSingleModelSequence(state, listOf(currentImg!!))
                }

                _uiState.update {
                    it.copy(
                        isRunning = false,
                        progressText = null,
                        loadedModel = orchestrator.loadedModel(),
                        statusBanner = "${state.testMode.label} 完成并已保存至本地证据库"
                    )
                }
            } catch (_: CancellationException) {
                _uiState.update {
                    it.copy(
                        isRunning = false,
                        progressText = null,
                        loadedModel = orchestrator.loadedModel(),
                        statusBanner = "已中止测试"
                    )
                }
            } catch (t: Throwable) {
                _uiState.update {
                    it.copy(
                        isRunning = false,
                        progressText = null,
                        loadedModel = orchestrator.loadedModel(),
                        statusBanner = "测试异常: ${t.message}"
                    )
                }
            }
        }
    }

    private suspend fun runSingleModelSequence(state: BenchmarkUiState, images: List<LoadedImageInput>) {
        val total = images.size
        images.forEachIndexed { idx, img ->
            val prompt = promptStateForImage(state, img)
            _uiState.update {
                it.copy(
                    currentImage = img,
                    manualRoiNorm = prompt.roiNorm,
                    manualPointNorm = prompt.promptPointNorm,
                    manualRoiVerified = prompt.roiVerifiedByUser,
                    manualRoiSource = prompt.roiSource,
                    progressText = "${state.selectedModel.shortCode} · ${idx + 1}/$total (${state.comparisonProtocol.label})"
                )
            }
            val fixedPt = if (state.comparisonProtocol == ComparisonProtocol.FIXED_PROMPT_CONTROL) prompt.promptPointNorm else null
            val fixedRoi = if (state.comparisonProtocol == ComparisonProtocol.FIXED_PROMPT_CONTROL) prompt.roiNorm else null
            val geom = if (state.selectedModel == CandidateModel.MODEL_C_U2NETP) state.roiGeometryMode else RoiGeometryMode.NA
            val artifacts = orchestrator.executeSingleRun(
                image = img,
                targetModel = state.selectedModel,
                testMode = state.testMode,
                requestedBackend = state.requestedBackend,
                comparisonMode = state.comparisonProtocol.id,
                fixedManualPointNorm = fixedPt,
                fixedManualRoiNorm = fixedRoi,
                roiVerifiedByUser = prompt.roiVerifiedByUser,
                roiGeometryMode = geom,
                cpuThreads = state.cpuThreads
            )
            publishArtifact(artifacts, img.displayName)
        }
    }

    private suspend fun runFairAbcSuite(state: BenchmarkUiState, img: LoadedImageInput) {
        val groupId = "fair_${UUID.randomUUID().toString().take(8)}"
        val sharedDetector = if (state.comparisonProtocol == ComparisonProtocol.FIXED_PROMPT_CONTROL) {
            orchestrator.buildFixedControlPrompt(
                pointNorm = state.manualPointNorm,
                roiNorm = state.manualRoiNorm,
                roiVerifiedByUser = state.manualRoiVerified,
                sharedAcrossModels = true
            )
        } else {
            _uiState.update { it.copy(progressText = "执行统一 Detector (1次共享检测)...") }
            orchestrator.detectAutoShared(img)
        }

        CandidateModel.entries.forEachIndexed { idx, model ->
            _uiState.update {
                it.copy(progressText = "三模型公平连测 (${idx + 1}/3): ${model.shortCode} · ${state.comparisonProtocol.label}")
            }
            val geom = if (model == CandidateModel.MODEL_C_U2NETP) state.roiGeometryMode else RoiGeometryMode.NA
            val artifacts = orchestrator.executeSingleRun(
                image = img,
                targetModel = model,
                testMode = TestMode.COLD,
                requestedBackend = state.requestedBackend,
                comparisonMode = state.comparisonProtocol.id,
                comparisonGroupId = groupId,
                roiVerifiedByUser = state.manualRoiVerified,
                precomputedDetectorResult = sharedDetector,
                roiGeometryMode = geom,
                cpuThreads = state.cpuThreads,
                forceReleaseAfterRun = true
            )
            publishArtifact(artifacts, img.displayName)
        }
    }

    private suspend fun runMemoryStabilitySuite(state: BenchmarkUiState, img: LoadedImageInput) {
        val sessionId = "memstab_${UUID.randomUUID().toString().take(8)}"
        for (round in 1..3) {
            orchestrator.runMemoryStabilityRound(
                stabilitySessionId = sessionId,
                roundIndex = round,
                image = img,
                targetModel = state.selectedModel,
                requestedBackend = state.requestedBackend,
                fixedPointNorm = state.manualPointNorm,
                fixedRoiNorm = state.manualRoiNorm,
                roiVerifiedByUser = state.manualRoiVerified,
                cpuThreads = state.cpuThreads
            ) { art, rec ->
                _uiState.update {
                    it.copy(
                        progressText = "3轮内存稳定性 · Round $round/3 · Step ${rec.stepIndex}/12 (${rec.stepType})"
                    )
                }
                val saved = repository.saveRun(art, img.displayName, rec)
                lastSavedRun = saved.runId to saved.runRelativeDir
                val readyNs = SystemClock.elapsedRealtimeNanos()
                _uiState.update { cur ->
                    cur.copy(
                        loadedModel = orchestrator.loadedModel(),
                        activeResult = buildActiveDisplay(art, saved, readyNs)
                    )
                }
            }
        }
    }

    private suspend fun runRoiGeometryComparison(state: BenchmarkUiState, img: LoadedImageInput) {
        val groupId = "geom_${UUID.randomUUID().toString().take(8)}"
        val sharedDetector = if (state.comparisonProtocol == ComparisonProtocol.FIXED_PROMPT_CONTROL) {
            orchestrator.buildFixedControlPrompt(
                pointNorm = state.manualPointNorm,
                roiNorm = state.manualRoiNorm,
                roiVerifiedByUser = state.manualRoiVerified,
                sharedAcrossModels = true
            )
        } else {
            orchestrator.detectAutoShared(img)
        }
        listOf(RoiGeometryMode.C1_STRETCH, RoiGeometryMode.C2_LETTERBOX).forEachIndexed { idx, geom ->
            _uiState.update {
                it.copy(progressText = "Model C ROI 几何对照 (${idx + 1}/2): ${geom.label}")
            }
            val art = orchestrator.executeSingleRun(
                image = img,
                targetModel = CandidateModel.MODEL_C_U2NETP,
                testMode = TestMode.COLD,
                requestedBackend = state.requestedBackend,
                comparisonMode = TestMode.ROI_GEOMETRY_AB.id,
                comparisonGroupId = groupId,
                roiVerifiedByUser = state.manualRoiVerified,
                precomputedDetectorResult = sharedDetector,
                roiGeometryMode = geom,
                cpuThreads = state.cpuThreads,
                forceReleaseAfterRun = true
            )
            publishArtifact(art, img.displayName)
        }
    }

    private suspend fun runTestMatrixSuite(state: BenchmarkUiState) {
        val readiness = MatrixAdmissionEvaluator.evaluate(state.matrixSlots)
        val activeSlots = state.matrixSlots.filter { it.image != null }
        repository.saveMatrixMetadata(state.matrixSlots)

        activeSlots.forEachIndexed { sIdx, slot ->
            val img = slot.image!!
            val refMask = if (slot.referenceMaskBinary != null) {
                ReferenceMaskInput(slot.referenceMaskWidth, slot.referenceMaskHeight, slot.referenceMaskBinary)
            } else null

            // Phase 1: FIXED_PROMPT_CONTROL -> 1x Cold + 2x Warm across A, B, C (strictly sharing same slot ROI & prompt)
            val fixedGroup = "mtx_fixed_${slot.slotId}_${UUID.randomUUID().toString().take(6)}"
            val fixedPrompt = orchestrator.buildFixedControlPrompt(
                pointNorm = slot.controlPointNorm,
                roiNorm = slot.controlRoiNorm,
                roiVerifiedByUser = slot.roiVerifiedByUser,
                sharedAcrossModels = true
            )
            CandidateModel.entries.forEach { model ->
                for (rep in 0..2) {
                    val isCold = rep == 0
                    val releaseAfter = rep == 2
                    _uiState.update {
                        it.copy(
                            currentImage = img,
                            progressText = "矩阵 [${readiness.admissionStatus.label} ${sIdx + 1}/${activeSlots.size}] ${slot.category.label} · 固定对照 ${model.shortCode} (${if (isCold) "Cold" else "Warm$rep"})"
                        )
                    }
                    val art = orchestrator.executeSingleRun(
                        image = img,
                        targetModel = model,
                        testMode = if (isCold) TestMode.COLD else TestMode.WARM,
                        requestedBackend = state.requestedBackend,
                        comparisonMode = ComparisonProtocol.FIXED_PROMPT_CONTROL.id,
                        comparisonGroupId = fixedGroup,
                        roiVerifiedByUser = slot.roiVerifiedByUser,
                        precomputedDetectorResult = fixedPrompt,
                        roiGeometryMode = if (model == CandidateModel.MODEL_C_U2NETP) state.roiGeometryMode else RoiGeometryMode.NA,
                        matrixCategory = slot.category.id,
                        matrixAdmissionStatus = readiness.verdictTag,
                        referenceMask = refMask,
                        cpuThreads = state.cpuThreads,
                        forceReleaseAfterRun = releaseAfter
                    )
                    publishArtifact(art, img.displayName)
                }
            }

            // Phase 2: AUTO_DETECT_END_TO_END -> 1x Shared Detector reused across A, B, C
            val autoGroup = "mtx_auto_${slot.slotId}_${UUID.randomUUID().toString().take(6)}"
            val sharedAuto = orchestrator.detectAutoShared(img)
            CandidateModel.entries.forEach { model ->
                _uiState.update {
                    it.copy(
                        currentImage = img,
                        progressText = "矩阵 [${readiness.admissionStatus.label} ${sIdx + 1}/${activeSlots.size}] ${slot.category.label} · 自动检测 ${model.shortCode}"
                    )
                }
                val art = orchestrator.executeSingleRun(
                    image = img,
                    targetModel = model,
                    testMode = TestMode.COLD,
                    requestedBackend = state.requestedBackend,
                    comparisonMode = ComparisonProtocol.AUTO_DETECT_END_TO_END.id,
                    comparisonGroupId = autoGroup,
                    precomputedDetectorResult = sharedAuto,
                    roiGeometryMode = if (model == CandidateModel.MODEL_C_U2NETP) state.roiGeometryMode else RoiGeometryMode.NA,
                    matrixCategory = slot.category.id,
                    matrixAdmissionStatus = readiness.verdictTag,
                    referenceMask = refMask,
                    cpuThreads = state.cpuThreads,
                    forceReleaseAfterRun = true
                )
                publishArtifact(art, img.displayName)
            }
        }
    }

    private fun applyCurrentImageWithPromptState(loaded: LoadedImageInput, banner: String) {
        _uiState.update { cur ->
            val prompt = promptStateForImage(cur, loaded)
            cur.copy(
                currentImage = loaded,
                manualRoiNorm = prompt.roiNorm,
                manualPointNorm = prompt.promptPointNorm,
                manualRoiVerified = prompt.roiVerifiedByUser,
                manualRoiSource = prompt.roiSource,
                statusBanner = banner
            )
        }
    }

    private fun promptStateForImage(state: BenchmarkUiState, img: LoadedImageInput): ConfirmedRoiPrompt {
        val saved = state.confirmedPromptsBySha[img.sha256]
        if (saved != null) return saved
        val matchingSlot = state.matrixSlots.firstOrNull { it.image?.sha256 == img.sha256 }
        if (matchingSlot != null) {
            return ConfirmedRoiPrompt(
                imageSha256 = img.sha256,
                roiNorm = RectF(matchingSlot.controlRoiNorm),
                promptPointNorm = matchingSlot.controlPointNorm,
                roiVerifiedByUser = matchingSlot.roiVerifiedByUser,
                roiSource = matchingSlot.roiSource,
                roiConfirmationStatus = matchingSlot.roiConfirmationStatus
            )
        }
        return ConfirmedRoiPrompt(
            imageSha256 = img.sha256,
            roiNorm = RectF(0.14f, 0.22f, 0.86f, 0.78f),
            promptPointNorm = Pair(0.50f, 0.50f),
            roiVerifiedByUser = false,
            roiSource = "DEFAULT_UNVERIFIED_ROI",
            roiConfirmationStatus = "ROI_UNVERIFIED"
        )
    }

    private suspend fun publishArtifact(artifacts: BenchmarkRunArtifacts, displayName: String) {
        val savedEntity = repository.saveRun(artifacts, displayName)
        lastSavedRun = savedEntity.runId to savedEntity.runRelativeDir
        val readyNs = SystemClock.elapsedRealtimeNanos()
        _uiState.update { cur ->
            cur.copy(
                loadedModel = orchestrator.loadedModel(),
                activeResult = buildActiveDisplay(artifacts, savedEntity, readyNs)
            )
        }
    }

    fun stopBenchmark() {
        activeJob?.cancel()
    }

    fun onContourFirstFrameDrawn(runId: String, drawnRealtimeNs: Long) {
        val current = _uiState.value.activeResult ?: return
        if (current.runId != runId || current.drawMeasured) return

        val uiDrawMs = ((drawnRealtimeNs - current.contourReadyRealtimeNs).coerceAtLeast(0L)) / 1_000_000.0
        val segToVisibleMs = current.segStartToPreDrawMs + uiDrawMs
        val e2eMs = current.e2eToPreDrawMs + uiDrawMs

        val updatedEntity = current.latestEntity.copy(
            uiFirstFrameDrawMs = uiDrawMs,
            segmentToContourVisibleMs = segToVisibleMs,
            fullTestE2eMs = e2eMs
        )
        _uiState.update { st ->
            if (st.activeResult?.runId == runId) {
                st.copy(
                    activeResult = st.activeResult.copy(
                        drawMeasured = true,
                        latestEntity = updatedEntity
                    )
                )
            } else st
        }

        viewModelScope.launch {
            repository.recordFirstFrameDrawn(
                runId = runId,
                runRelativeDir = current.runRelativeDir,
                uiDrawMs = uiDrawMs,
                segToVisibleMs = segToVisibleMs,
                e2eMs = e2eMs
            )
        }
    }

    fun inspectHistoryRun(entity: BenchmarkRunEntity) {
        viewModelScope.launch {
            val loadedDisplay = withContext(Dispatchers.IO) {
                val overlayFile = diskStore.getRunOverlayFile(entity.runRelativeDir)
                val procFile = diskStore.getRunProcessedMaskFile(entity.runRelativeDir)
                val origFile = diskStore.getRunOriginalMaskFile(entity.runRelativeDir)

                val overlayBmp = if (overlayFile.exists()) BitmapFactory.decodeFile(overlayFile.absolutePath) else null
                val procBmp = if (procFile.exists()) BitmapFactory.decodeFile(procFile.absolutePath) else null
                val origBmp = if (origFile.exists()) BitmapFactory.decodeFile(origFile.absolutePath) else null

                val contourFile = File(overlayFile.parentFile, "contour.json")
                val contourPts = mutableListOf<ContourPoint>()
                if (contourFile.exists()) {
                    try {
                        val arr = JSONObject(contourFile.readText()).optJSONArray("points_normalized")
                        if (arr != null) {
                            for (i in 0 until arr.length()) {
                                val pt = arr.getJSONArray(i)
                                contourPts.add(ContourPoint(pt.getDouble(0).toFloat(), pt.getDouble(1).toFloat()))
                            }
                        }
                    } catch (_: Throwable) {
                    }
                }

                val modelEnum = CandidateModel.entries.firstOrNull { it.id == entity.modelId }
                    ?: CandidateModel.MODEL_A_MAGICTOUCH
                val statusEnum = RunStatus.entries.firstOrNull { it.name == entity.status } ?: RunStatus.ERROR

                ActiveDisplayResult(
                    runId = entity.runId,
                    runRelativeDir = entity.runRelativeDir,
                    model = modelEnum,
                    status = statusEnum,
                    errorMessage = entity.errorMessage,
                    t00StartRealtimeNs = 0L,
                    segStartToPreDrawMs = entity.segmentToContourVisibleMs,
                    e2eToPreDrawMs = entity.fullTestE2eMs,
                    contourReadyRealtimeNs = 0L,
                    drawMeasured = true,
                    overlayBitmap = overlayBmp,
                    processedMaskBitmap = procBmp,
                    originalMaskBitmap = origBmp,
                    contourNormalized = contourPts,
                    latestEntity = entity
                )
            }

            _uiState.update {
                it.copy(
                    activeResult = loadedDisplay,
                    statusBanner = "已载入历史记录: ${entity.runId}"
                )
            }
        }
    }

    fun exportEvidenceZip(destinationUri: Uri) {
        viewModelScope.launch {
            _uiState.update { it.copy(isExporting = true, statusBanner = "正在打包并校验 Evidence ZIP...") }
            try {
                val allRuns = repository.getAllRunsChronological()
                val outcome = diskStore.exportEvidenceZipToUri(destinationUri, allRuns)
                _uiState.update {
                    it.copy(
                        isExporting = false,
                        statusBanner = "导出成功: ${outcome.runCount} 条记录 / ${outcome.fileCount} 个文件 (含全量 SHA-256 校验)"
                    )
                }
            } catch (t: Throwable) {
                _uiState.update {
                    it.copy(
                        isExporting = false,
                        statusBanner = "Evidence ZIP 导出失败: ${t.message}"
                    )
                }
            }
        }
    }

    fun clearAllHistory() {
        viewModelScope.launch {
            repository.clearAll()
            _uiState.update {
                it.copy(
                    showClearConfirmDialog = false,
                    activeResult = null,
                    statusBanner = "已清空全部测试记录与本地证据文件"
                )
            }
        }
    }

    private fun buildActiveDisplay(
        artifacts: BenchmarkRunArtifacts,
        entity: BenchmarkRunEntity,
        readyNs: Long
    ): ActiveDisplayResult {
        return ActiveDisplayResult(
            runId = artifacts.runId,
            runRelativeDir = entity.runRelativeDir,
            model = artifacts.model,
            status = artifacts.status,
            errorMessage = artifacts.errorMessage,
            t00StartRealtimeNs = artifacts.timings.t00StartRealtimeNs,
            segStartToPreDrawMs = artifacts.timings.segmentToContourVisibleMs,
            e2eToPreDrawMs = artifacts.timings.fullTestE2eMs,
            contourReadyRealtimeNs = readyNs,
            drawMeasured = artifacts.status != RunStatus.SUCCESS,
            overlayBitmap = artifacts.overlayBitmap,
            processedMaskBitmap = artifacts.processedMaskBitmap,
            originalMaskBitmap = artifacts.originalMaskBitmap,
            contourNormalized = artifacts.contour?.pointsNormalized ?: emptyList(),
            latestEntity = entity
        )
    }

    override fun onCleared() {
        super.onCleared()
        detectorEngine.close()
    }
}
