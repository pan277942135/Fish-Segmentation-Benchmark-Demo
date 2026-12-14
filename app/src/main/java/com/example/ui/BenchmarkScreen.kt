package com.example.ui

import android.net.Uri
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.Archive
import androidx.compose.material.icons.filled.DeleteSweep
import androidx.compose.material.icons.filled.PhotoLibrary
import androidx.compose.material.icons.filled.PlayArrow
import androidx.compose.material.icons.filled.Stop
import androidx.compose.material.icons.outlined.Collections
import androidx.compose.material.icons.outlined.Info
import androidx.compose.material.icons.outlined.Memory
import androidx.compose.material.icons.outlined.TouchApp
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.TopAppBar
import androidx.compose.material3.TopAppBarDefaults
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.example.R
import com.example.benchmark.core.CandidateModel
import com.example.benchmark.core.ComparisonProtocol
import com.example.benchmark.core.InferenceBackend
import com.example.benchmark.core.RoiGeometryMode
import com.example.benchmark.core.TestMode
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

@OptIn(ExperimentalMaterial3Api::class, ExperimentalLayoutApi::class)
@Composable
fun BenchmarkScreen(viewModel: BenchmarkViewModel) {
    val state by viewModel.uiState.collectAsStateWithLifecycle()
    val history by viewModel.historyRuns.collectAsStateWithLifecycle()
    val summaries by viewModel.summaryStats.collectAsStateWithLifecycle()

    val pickSinglePhoto = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickVisualMedia()
    ) { uri: Uri? ->
        if (uri != null) viewModel.selectSingleImageUri(uri)
    }

    val pickBatchPhotos = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickMultipleVisualMedia(maxItems = 30)
    ) { uris: List<Uri> ->
        if (uris.isNotEmpty()) viewModel.selectBatchImageUris(uris)
    }

    var pendingMatrixSlotId by remember { mutableStateOf<String?>(null) }

    val pickMatrixSlotPhoto = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickVisualMedia()
    ) { uri: Uri? ->
        val slotId = pendingMatrixSlotId
        if (uri != null && slotId != null) {
            viewModel.assignMatrixSlotUri(slotId, uri)
        }
        pendingMatrixSlotId = null
    }

    val pickMatrixBatchPhotos = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.PickMultipleVisualMedia(maxItems = 10)
    ) { uris: List<Uri> ->
        if (uris.isNotEmpty()) viewModel.assignBatchUrisToMatrix(uris)
    }

    val exportZipLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.CreateDocument("application/zip")
    ) { uri: Uri? ->
        if (uri != null) viewModel.exportEvidenceZip(uri)
    }

    Scaffold(
        contentWindowInsets = WindowInsets.safeDrawing,
        topBar = {
            TopAppBar(
                colors = TopAppBarDefaults.topAppBarColors(
                    containerColor = MaterialTheme.colorScheme.background
                ),
                title = {
                    Column {
                        Text(
                            text = stringResource(R.string.app_name),
                            style = MaterialTheme.typography.titleLarge
                        )
                        Text(
                            text = stringResource(R.string.app_subtitle),
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                    }
                },
                actions = {
                    IconButton(
                        onClick = { viewModel.setRegistrySheetVisible(true) },
                        modifier = Modifier.testTag("open_registry_button")
                    ) {
                        Icon(
                            imageVector = Icons.Outlined.Info,
                            contentDescription = stringResource(R.string.btn_model_registry)
                        )
                    }
                    IconButton(
                        onClick = {
                            val ts = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
                            exportZipLauncher.launch("FishSeg_Evidence_$ts.zip")
                        },
                        enabled = history.isNotEmpty() && !state.isExporting,
                        modifier = Modifier.testTag("top_export_zip_button")
                    ) {
                        Icon(
                            imageVector = Icons.Default.Archive,
                            contentDescription = stringResource(R.string.btn_export_evidence)
                        )
                    }
                }
            )
        }
    ) { innerPadding ->
        Box(
            modifier = Modifier
                .fillMaxSize()
                .padding(innerPadding),
            contentAlignment = Alignment.TopCenter
        ) {
            LazyColumn(
                modifier = Modifier
                    .fillMaxSize()
                    .widthIn(max = 760.dp)
                    .testTag("benchmark_list"),
                contentPadding = PaddingValues(horizontal = 16.dp, vertical = 10.dp),
                verticalArrangement = Arrangement.spacedBy(14.dp)
            ) {
                // Status / feedback banner
                item {
                    AnimatedVisibility(visible = state.statusBanner != null) {
                        Surface(
                            color = MaterialTheme.colorScheme.primaryContainer,
                            shape = RoundedCornerShape(12.dp),
                            modifier = Modifier.fillMaxWidth()
                        ) {
                            Row(
                                modifier = Modifier.padding(horizontal = 12.dp, vertical = 8.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.SpaceBetween
                            ) {
                                Text(
                                    text = state.statusBanner ?: "",
                                    style = MaterialTheme.typography.bodyMedium,
                                    color = MaterialTheme.colorScheme.onPrimaryContainer,
                                    modifier = Modifier.weight(1f)
                                )
                                TextButton(onClick = { viewModel.dismissStatusBanner() }) {
                                    Text("关闭")
                                }
                            }
                        }
                    }
                }

                // 1. Photo selection & original preview
                item {
                    SectionHeader(
                        title = stringResource(R.string.section_image_preview),
                        trailing = {
                            if (state.batchImages.isNotEmpty()) {
                                StatusBadge(
                                    text = "批量队列 ${state.batchImages.size} 张",
                                    container = MaterialTheme.colorScheme.secondaryContainer,
                                    content = MaterialTheme.colorScheme.onSecondaryContainer
                                )
                            }
                        }
                    )
                    Card(
                        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                        shape = RoundedCornerShape(16.dp)
                    ) {
                        Column(
                            modifier = Modifier.padding(14.dp),
                            verticalArrangement = Arrangement.spacedBy(10.dp)
                        ) {
                            FlowRow(
                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                                verticalArrangement = Arrangement.spacedBy(8.dp)
                            ) {
                                Button(
                                    onClick = {
                                        pickSinglePhoto.launch(
                                            PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                                        )
                                    },
                                    modifier = Modifier.testTag("pick_photo_button")
                                ) {
                                    Icon(
                                        imageVector = Icons.Default.PhotoLibrary,
                                        contentDescription = null,
                                        modifier = Modifier.size(18.dp)
                                    )
                                    Spacer(modifier = Modifier.width(6.dp))
                                    Text(stringResource(R.string.btn_pick_photo))
                                }

                                OutlinedButton(
                                    onClick = {
                                        pickBatchPhotos.launch(
                                            PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                                        )
                                    },
                                    modifier = Modifier.testTag("pick_batch_button")
                                ) {
                                    Icon(
                                        imageVector = Icons.Outlined.Collections,
                                        contentDescription = null,
                                        modifier = Modifier.size(18.dp)
                                    )
                                    Spacer(modifier = Modifier.width(6.dp))
                                    Text(stringResource(R.string.btn_pick_batch))
                                }

                                OutlinedButton(
                                    onClick = { viewModel.loadSampleImage(isCarp = false) },
                                    modifier = Modifier.testTag("sample_bass_button")
                                ) {
                                    Text(stringResource(R.string.btn_sample_bass))
                                }

                                OutlinedButton(
                                    onClick = { viewModel.loadSampleImage(isCarp = true) },
                                    modifier = Modifier.testTag("sample_carp_button")
                                ) {
                                    Text(stringResource(R.string.btn_sample_carp))
                                }
                            }

                            val img = state.currentImage
                            if (img == null) {
                                Surface(
                                    color = MaterialTheme.colorScheme.surfaceVariant,
                                    shape = RoundedCornerShape(12.dp),
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .height(160.dp)
                                ) {
                                    Box(contentAlignment = Alignment.Center, modifier = Modifier.padding(16.dp)) {
                                        Text(
                                            text = stringResource(R.string.empty_image_hint),
                                            style = MaterialTheme.typography.bodyMedium,
                                            color = MaterialTheme.colorScheme.onSurfaceVariant
                                        )
                                    }
                                }
                            } else {
                                InteractiveImagePreviewBox(
                                    bitmap = img.bitmap,
                                    fixedPromptEnabled = state.fixedManualPromptEnabled,
                                    manualPointNorm = state.manualPointNorm,
                                    manualRoiNorm = state.manualRoiNorm,
                                    onPointTapped = { nx, ny -> viewModel.setManualPoint(nx, ny) },
                                    onRoiDragged = { roi -> viewModel.setManualRoi(roi) }
                                )

                                Row(
                                    modifier = Modifier.fillMaxWidth(),
                                    horizontalArrangement = Arrangement.SpaceBetween,
                                    verticalAlignment = Alignment.CenterVertically
                                ) {
                                    Text(
                                        text = "${img.width}×${img.height} · sha256:${img.sha256.take(10)}",
                                        style = MaterialTheme.typography.labelSmall,
                                        color = MaterialTheme.colorScheme.onSurfaceVariant
                                    )
                                    Row(verticalAlignment = Alignment.CenterVertically) {
                                        Icon(
                                            imageVector = Icons.Outlined.TouchApp,
                                            contentDescription = null,
                                            tint = MaterialTheme.colorScheme.primary,
                                            modifier = Modifier.size(16.dp)
                                        )
                                        Spacer(modifier = Modifier.width(4.dp))
                                        Text(
                                            text = "固定提示",
                                            style = MaterialTheme.typography.labelMedium
                                        )
                                        Spacer(modifier = Modifier.width(6.dp))
                                        Switch(
                                            checked = state.fixedManualPromptEnabled,
                                            onCheckedChange = { viewModel.toggleFixedManualPrompt(it) },
                                            modifier = Modifier.testTag("fixed_prompt_switch")
                                        )
                                    }
                                }

                                if (state.fixedManualPromptEnabled) {
                                    Row(
                                        modifier = Modifier.fillMaxWidth(),
                                        horizontalArrangement = Arrangement.SpaceBetween,
                                        verticalAlignment = Alignment.CenterVertically
                                    ) {
                                        StatusBadge(
                                            text = if (state.manualRoiVerified) "ROI_CONFIRMED (已确认)" else "ROI_UNVERIFIED (未确认)",
                                            container = if (state.manualRoiVerified) MaterialTheme.colorScheme.secondaryContainer else MaterialTheme.colorScheme.errorContainer,
                                            content = if (state.manualRoiVerified) MaterialTheme.colorScheme.onSecondaryContainer else MaterialTheme.colorScheme.onErrorContainer
                                        )
                                        Text(
                                            text = state.manualRoiSource,
                                            style = MaterialTheme.typography.labelSmall,
                                            color = MaterialTheme.colorScheme.onSurfaceVariant
                                        )
                                    }
                                    OutlinedButton(
                                        onClick = { viewModel.confirmCurrentImageRoi() },
                                        modifier = Modifier
                                            .fillMaxWidth()
                                            .testTag("confirm_roi_button")
                                    ) {
                                        Text(
                                            if (state.manualRoiVerified) "重新确认当前 ROI 与提示点" else "确认当前 ROI 与提示点 (三模型共享)"
                                        )
                                    }
                                    Text(
                                        text = stringResource(R.string.fixed_prompt_hint),
                                        style = MaterialTheme.typography.labelSmall,
                                        color = MaterialTheme.colorScheme.tertiary
                                    )
                                }
                            }
                        }
                    }
                }

                // 2. Model A / B / C single selection
                item {
                    SectionHeader(
                        title = stringResource(R.string.section_model_select),
                        trailing = {
                            if (state.loadedModel != null) {
                                TextButton(
                                    onClick = { viewModel.releaseLoadedModel() },
                                    enabled = !state.isRunning,
                                    modifier = Modifier.testTag("release_model_button")
                                ) {
                                    Icon(
                                        imageVector = Icons.Outlined.Memory,
                                        contentDescription = null,
                                        modifier = Modifier.size(16.dp)
                                    )
                                    Spacer(modifier = Modifier.width(4.dp))
                                    Text(stringResource(R.string.btn_release_model))
                                }
                            }
                        }
                    )
                    Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        CandidateModel.entries.forEach { model ->
                            ModelSelectionCard(
                                model = model,
                                selected = state.selectedModel == model,
                                isLoadedInMemory = state.loadedModel == model,
                                onSelect = { viewModel.selectModel(model) }
                            )
                        }
                    }
                }

                // 3. Test Mode, Backend & Start CTA
                item {
                    SectionHeader(title = stringResource(R.string.section_test_mode))
                    Card(
                        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
                        shape = RoundedCornerShape(16.dp)
                    ) {
                        Column(
                            modifier = Modifier.padding(14.dp),
                            verticalArrangement = Arrangement.spacedBy(10.dp)
                        ) {
                            FlowRow(
                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                                verticalArrangement = Arrangement.spacedBy(6.dp)
                            ) {
                                TestMode.entries.forEach { mode ->
                                    FilterChip(
                                        selected = state.testMode == mode,
                                        onClick = { viewModel.selectTestMode(mode) },
                                        label = { Text(mode.label, style = MaterialTheme.typography.labelMedium) },
                                        modifier = Modifier.testTag("mode_chip_${mode.id}")
                                    )
                                }
                            }

                            if (state.testMode == TestMode.CONTINUOUS) {
                                Row(
                                    modifier = Modifier.fillMaxWidth(),
                                    verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.SpaceBetween
                                ) {
                                    Text(
                                        text = "连续次数: ${state.continuousCount} 次",
                                        style = MaterialTheme.typography.labelMedium
                                    )
                                    Slider(
                                        value = state.continuousCount.toFloat(),
                                        onValueChange = { viewModel.updateContinuousCount(it.toInt()) },
                                        valueRange = 3f..30f,
                                        modifier = Modifier.weight(1f).padding(start = 12.dp)
                                    )
                                }
                            }

                            Text(
                                text = "对比协议 (Prompt / Detector 分离)",
                                style = MaterialTheme.typography.labelMedium,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                            FlowRow(
                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                                verticalArrangement = Arrangement.spacedBy(6.dp)
                            ) {
                                ComparisonProtocol.entries.forEach { proto ->
                                    FilterChip(
                                        selected = state.comparisonProtocol == proto,
                                        onClick = { viewModel.selectComparisonProtocol(proto) },
                                        label = { Text(proto.label, style = MaterialTheme.typography.labelMedium) },
                                        modifier = Modifier.testTag("protocol_chip_${proto.id}")
                                    )
                                }
                            }

                            if (state.selectedModel == CandidateModel.MODEL_C_U2NETP || state.testMode == TestMode.FAIR_ABC_SUITE || state.testMode == TestMode.TEST_MATRIX) {
                                Text(
                                    text = "Model C ROI 几何预处理",
                                    style = MaterialTheme.typography.labelMedium,
                                    color = MaterialTheme.colorScheme.onSurfaceVariant
                                )
                                FlowRow(
                                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                                    verticalArrangement = Arrangement.spacedBy(6.dp)
                                ) {
                                    listOf(RoiGeometryMode.C1_STRETCH, RoiGeometryMode.C2_LETTERBOX).forEach { geom ->
                                        FilterChip(
                                            selected = state.roiGeometryMode == geom,
                                            onClick = { viewModel.selectRoiGeometryMode(geom) },
                                            label = { Text(geom.label, style = MaterialTheme.typography.labelMedium) },
                                            modifier = Modifier.testTag("roi_geom_chip_${geom.id}")
                                        )
                                    }
                                }
                            }

                            if (state.testMode == TestMode.TEST_MATRIX) {
                                OutlinedButton(
                                    onClick = { viewModel.setMatrixSheetVisible(true) },
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .testTag("configure_matrix_button")
                                ) {
                                    Text("配置 5 类测试矩阵 (${state.matrixReadiness.admissionStatus.label} · ${state.matrixReadiness.assignedSlots}/${state.matrixSlots.size})")
                                }
                            }

                            FlowRow(
                                horizontalArrangement = Arrangement.spacedBy(8.dp),
                                verticalArrangement = Arrangement.spacedBy(6.dp)
                            ) {
                                InferenceBackend.entries.forEach { backend ->
                                    FilterChip(
                                        selected = state.requestedBackend == backend,
                                        onClick = { viewModel.selectBackend(backend) },
                                        label = { Text(backend.label, style = MaterialTheme.typography.labelMedium) },
                                        modifier = Modifier.testTag("backend_chip_${backend.id}")
                                    )
                                }
                                listOf(2, 4, 6).forEach { threads ->
                                    FilterChip(
                                        selected = state.cpuThreads == threads,
                                        onClick = { viewModel.updateCpuThreads(threads) },
                                        label = { Text("${threads}T", style = MaterialTheme.typography.labelMedium) }
                                    )
                                }
                            }

                            if (state.requestedBackend != InferenceBackend.CPU) {
                                Text(
                                    text = "注意: 非 CPU 后端将独立记录，禁止与 Round 1 CPU 基线混合统计。",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = MaterialTheme.colorScheme.tertiary
                                )
                            }

                            if (state.isRunning) {
                                LinearProgressIndicator(modifier = Modifier.fillMaxWidth())
                                Text(
                                    text = state.progressText ?: "测试执行中...",
                                    style = MaterialTheme.typography.labelMedium,
                                    color = MaterialTheme.colorScheme.primary
                                )
                                Button(
                                    onClick = { viewModel.stopBenchmark() },
                                    colors = ButtonDefaults.buttonColors(
                                        containerColor = MaterialTheme.colorScheme.error
                                    ),
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .height(50.dp)
                                        .testTag("stop_test_button")
                                ) {
                                    Icon(imageVector = Icons.Default.Stop, contentDescription = null)
                                    Spacer(modifier = Modifier.width(6.dp))
                                    Text(stringResource(R.string.btn_stop_test))
                                }
                            } else {
                                    val canStart = state.currentImage != null || state.testMode == TestMode.TEST_MATRIX
                                Button(
                                    onClick = { viewModel.startBenchmark() },
                                    enabled = canStart,
                                    modifier = Modifier
                                        .fillMaxWidth()
                                        .height(52.dp)
                                        .testTag("start_test_button")
                                ) {
                                    Icon(imageVector = Icons.Default.PlayArrow, contentDescription = null)
                                    Spacer(modifier = Modifier.width(6.dp))
                                    Text(
                                        text = "${stringResource(R.string.btn_start_test)} (${state.selectedModel.shortCode} · ${state.testMode.label})",
                                        style = MaterialTheme.typography.titleMedium
                                    )
                                }
                            }
                        }
                    }
                }

                // 4. Real Mask & Closed Contour output
                item {
                    SectionHeader(title = stringResource(R.string.section_contour_result))
                    ContourResultDisplayCard(
                        activeResult = state.activeResult,
                        selectedTab = state.activeDisplayTab,
                        onSelectTab = { viewModel.selectDisplayTab(it) },
                        onFirstFrameDrawn = { runId, drawnNs ->
                            viewModel.onContourFirstFrameDrawn(runId, drawnNs)
                        }
                    )
                }

                // 5. Real-time Timing & Memory Telemetry
                if (state.activeResult != null) {
                    item {
                        SectionHeader(title = stringResource(R.string.section_telemetry))
                        TelemetryDashboardCard(entity = state.activeResult!!.latestEntity)
                    }
                }

                // 6. Summary & Persistent History + Export ZIP
                item {
                    SectionHeader(
                        title = "${stringResource(R.string.section_history)} (${history.size})",
                        trailing = {
                            if (history.isNotEmpty()) {
                                TextButton(
                                    onClick = { viewModel.setClearDialogVisible(true) },
                                    modifier = Modifier.testTag("clear_history_button")
                                ) {
                                    Icon(
                                        imageVector = Icons.Default.DeleteSweep,
                                        contentDescription = null,
                                        modifier = Modifier.size(16.dp),
                                        tint = MaterialTheme.colorScheme.error
                                    )
                                    Spacer(modifier = Modifier.width(4.dp))
                                    Text(
                                        text = stringResource(R.string.btn_clear_history),
                                        color = MaterialTheme.colorScheme.error
                                    )
                                }
                            }
                        }
                    )
                }

                if (summaries.isNotEmpty()) {
                    item {
                        SummaryComparisonCard(summaries = summaries)
                    }
                }

                if (history.isEmpty()) {
                    item {
                        Surface(
                            color = MaterialTheme.colorScheme.surface,
                            shape = RoundedCornerShape(14.dp),
                            modifier = Modifier.fillMaxWidth()
                        ) {
                            Text(
                                text = stringResource(R.string.empty_history_hint),
                                style = MaterialTheme.typography.bodyMedium,
                                color = MaterialTheme.colorScheme.onSurfaceVariant,
                                modifier = Modifier.padding(16.dp)
                            )
                        }
                    }
                } else {
                    items(history.take(40), key = { it.runId }) { run ->
                        HistoryRunRowCard(
                            run = run,
                            isActive = state.activeResult?.runId == run.runId,
                            onClick = { viewModel.inspectHistoryRun(run) }
                        )
                    }
                }

                // Bottom One-Click Evidence ZIP Export CTA
                item {
                    Button(
                        onClick = {
                            val ts = SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(Date())
                            exportZipLauncher.launch("FishSeg_Evidence_$ts.zip")
                        },
                        enabled = history.isNotEmpty() && !state.isExporting,
                        colors = ButtonDefaults.buttonColors(
                            containerColor = MaterialTheme.colorScheme.secondary,
                            contentColor = MaterialTheme.colorScheme.onSecondary
                        ),
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(52.dp)
                            .testTag("export_evidence_zip_button")
                    ) {
                        if (state.isExporting) {
                            CircularProgressIndicator(
                                modifier = Modifier.size(18.dp),
                                strokeWidth = 2.dp,
                                color = MaterialTheme.colorScheme.onSecondary
                            )
                        } else {
                            Icon(imageVector = Icons.Default.Archive, contentDescription = null)
                        }
                        Spacer(modifier = Modifier.width(8.dp))
                        Text(
                            text = "${stringResource(R.string.btn_export_evidence)} (${history.size}条记录)",
                            style = MaterialTheme.typography.titleMedium
                        )
                    }
                    Spacer(modifier = Modifier.height(24.dp))
                }
            }
        }
    }

    if (state.showRegistrySheet) {
        ModelRegistryBottomSheet(onDismiss = { viewModel.setRegistrySheetVisible(false) })
    }

    if (state.showMatrixSheet) {
        TestMatrixBottomSheet(
            slots = state.matrixSlots,
            readiness = state.matrixReadiness,
            onPickSlotPhoto = { slotId ->
                pendingMatrixSlotId = slotId
                pickMatrixSlotPhoto.launch(
                    PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                )
            },
            onEditSlotRoi = { slotId -> viewModel.openMatrixSlotRoiEditor(slotId) },
            onPickBatchFill = {
                pickMatrixBatchPhotos.launch(
                    PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly)
                )
            },
            onSeedSampleSlots = { viewModel.seedSampleMatrixSlots() },
            onDismiss = { viewModel.setMatrixSheetVisible(false) }
        )
    }

    val editingSlot = state.editingMatrixSlotId?.let { targetId ->
        state.matrixSlots.firstOrNull { it.slotId == targetId && it.image != null }
    }
    if (editingSlot != null) {
        MatrixSlotRoiEditorDialog(
            slot = editingSlot,
            onSaveAndConfirm = { roi, pt ->
                viewModel.updateAndConfirmMatrixSlotRoi(editingSlot.slotId, roi, pt)
            },
            onDismiss = { viewModel.openMatrixSlotRoiEditor(null) }
        )
    }

    if (state.showClearConfirmDialog) {
        AlertDialog(
            onDismissRequest = { viewModel.setClearDialogVisible(false) },
            title = { Text("确认清空全部历史证据？") },
            text = { Text("此操作将删除本地 Room 记录及所有 Mask、轮廓图和计时日志，且不可恢复。") },
            confirmButton = {
                Button(
                    onClick = { viewModel.clearAllHistory() },
                    colors = ButtonDefaults.buttonColors(containerColor = MaterialTheme.colorScheme.error)
                ) {
                    Text("确认清空")
                }
            },
            dismissButton = {
                TextButton(onClick = { viewModel.setClearDialogVisible(false) }) {
                    Text("取消")
                }
            }
        )
    }
}
