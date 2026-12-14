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
import com.example.benchmark.core.ContourPoint
import com.example.benchmark.core.ImageLoaderHelper
import com.example.benchmark.core.InferenceBackend
import com.example.benchmark.core.LoadedImageInput
import com.example.benchmark.core.RunStatus
import com.example.benchmark.core.TelemetryMonitor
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
    val continuousCount: Int = 20,
    val requestedBackend: InferenceBackend = InferenceBackend.CPU,
    val cpuThreads: Int = 4,
    val fixedManualPromptEnabled: Boolean = false,
    val manualPointNorm: Pair<Float, Float>? = null,
    val manualRoiNorm: RectF? = null,
    val isRunning: Boolean = false,
    val progressText: String? = null,
    val activeDisplayTab: MaskDisplayTab = MaskDisplayTab.OVERLAY,
    val activeResult: ActiveDisplayResult? = null,
    val statusBanner: String? = null,
    val showRegistrySheet: Boolean = false,
    val showClearConfirmDialog: Boolean = false,
    val isExporting: Boolean = false
)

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
                _uiState.update {
                    it.copy(
                        currentImage = loaded,
                        manualPointNorm = null,
                        manualRoiNorm = null,
                        statusBanner = "已加载图片: ${loaded.displayName} (${loaded.width}×${loaded.height})"
                    )
                }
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
                _uiState.update {
                    it.copy(
                        batchImages = loadedList,
                        currentImage = loadedList.first(),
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

    fun loadSampleImage(isCarp: Boolean) {
        viewModelScope.launch {
            try {
                val resId = if (isCarp) R.drawable.img_sample_fish_carp else R.drawable.img_sample_fish_bass
                val label = if (isCarp) "sample_carp_handheld.jpg" else "sample_bass_deck.jpg"
                val loaded = imageLoader.loadFromDrawableRes(resId, label)
                _uiState.update {
                    it.copy(
                        currentImage = loaded,
                        manualPointNorm = null,
                        manualRoiNorm = null,
                        statusBanner = "已加载内置示例: $label (${loaded.width}×${loaded.height})"
                    )
                }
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
        _uiState.update {
            it.copy(
                fixedManualPromptEnabled = enabled,
                manualPointNorm = if (enabled) it.manualPointNorm ?: Pair(0.5f, 0.5f) else null,
                manualRoiNorm = if (enabled) it.manualRoiNorm else null
            )
        }
    }

    fun setManualPoint(xNorm: Float, yNorm: Float) {
        _uiState.update {
            it.copy(
                fixedManualPromptEnabled = true,
                manualPointNorm = Pair(xNorm.coerceIn(0.02f, 0.98f), yNorm.coerceIn(0.02f, 0.98f))
            )
        }
    }

    fun setManualRoi(roiNorm: RectF?) {
        _uiState.update {
            it.copy(
                fixedManualPromptEnabled = true,
                manualRoiNorm = roiNorm,
                manualPointNorm = if (roiNorm != null) Pair(roiNorm.centerX(), roiNorm.centerY()) else it.manualPointNorm
            )
        }
    }

    fun selectDisplayTab(tab: MaskDisplayTab) {
        _uiState.update { it.copy(activeDisplayTab = tab) }
    }

    fun setRegistrySheetVisible(visible: Boolean) {
        _uiState.update { it.copy(showRegistrySheet = visible) }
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
            val (releaseMs, sample) = orchestrator.releaseActiveModel()
            if (sample != null) {
                lastSavedRun?.let { (runId, relDir) ->
                    repository.recordModelRelease(runId, relDir, releaseMs, sample)
                }
            }
            _uiState.update {
                it.copy(
                    loadedModel = orchestrator.loadedModel(),
                    statusBanner = "已释放模型资源 (${String.format("%.1f", releaseMs)} ms)"
                )
            }
        }
    }

    fun startBenchmark() {
        val state = _uiState.value
        if (state.isRunning) return

        val imagesToRun: List<LoadedImageInput> = when (state.testMode) {
            TestMode.BATCH -> {
                if (state.batchImages.isNotEmpty()) state.batchImages
                else listOfNotNull(state.currentImage)
            }
            else -> listOfNotNull(state.currentImage)
        }

        if (imagesToRun.isEmpty()) {
            _uiState.update { it.copy(statusBanner = "请先从相册选择鱼获照片或加载示例图") }
            return
        }

        val iterations = when (state.testMode) {
            TestMode.CONTINUOUS -> state.continuousCount
            TestMode.BATCH -> imagesToRun.size
            else -> 1
        }

        activeJob = viewModelScope.launch {
            _uiState.update {
                it.copy(
                    isRunning = true,
                    progressText = if (iterations > 1) "准备执行 1 / $iterations..." else "正在执行 ${state.selectedModel.shortCode} 推理...",
                    statusBanner = null
                )
            }

            try {
                for (idx in 0 until iterations) {
                    val img = if (state.testMode == TestMode.BATCH) imagesToRun[idx] else imagesToRun.first()
                    if (iterations > 1) {
                        _uiState.update {
                            it.copy(
                                currentImage = img,
                                progressText = "${state.selectedModel.shortCode} 运行中: ${idx + 1} / $iterations"
                            )
                        }
                    }

                    val manualPt = if (state.fixedManualPromptEnabled) state.manualPointNorm else null
                    val manualRoi = if (state.fixedManualPromptEnabled) state.manualRoiNorm else null

                    val artifacts = orchestrator.executeSingleRun(
                        image = img,
                        targetModel = state.selectedModel,
                        testMode = state.testMode,
                        requestedBackend = state.requestedBackend,
                        fixedManualPointNorm = manualPt,
                        fixedManualRoiNorm = manualRoi,
                        cpuThreads = state.cpuThreads
                    )

                    val savedEntity = repository.saveRun(artifacts, img.displayName)
                    lastSavedRun = savedEntity.runId to savedEntity.runRelativeDir
                    val readyNs = SystemClock.elapsedRealtimeNanos()

                    _uiState.update { cur ->
                        cur.copy(
                            loadedModel = orchestrator.loadedModel(),
                            activeResult = buildActiveDisplay(artifacts, savedEntity, readyNs)
                        )
                    }
                }

                _uiState.update {
                    it.copy(
                        isRunning = false,
                        progressText = null,
                        statusBanner = if (iterations > 1) {
                            "${state.selectedModel.shortCode} 完成 $iterations 次测试并已保存"
                        } else {
                            "${state.selectedModel.shortCode} 测试完成并已保存至本地证据库"
                        }
                    )
                }
            } catch (_: CancellationException) {
                _uiState.update {
                    it.copy(
                        isRunning = false,
                        progressText = null,
                        loadedModel = orchestrator.loadedModel(),
                        statusBanner = "已中止连续/批量测试"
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
                        statusBanner = "导出成功: ${outcome.runCount} 条记录 / ${outcome.fileCount} 个文件 (含 SHA-256 校验)"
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
