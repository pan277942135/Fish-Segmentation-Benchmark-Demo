package com.example.ui

import android.graphics.Bitmap
import android.graphics.RectF
import android.os.SystemClock
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectDragGestures
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CheckCircle
import androidx.compose.material.icons.filled.ErrorOutline
import androidx.compose.material.icons.filled.Memory
import androidx.compose.material.icons.filled.Schedule
import androidx.compose.material.icons.outlined.Info
import androidx.compose.material.icons.outlined.Layers
import androidx.compose.material3.Card
import androidx.compose.material3.CardDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.RadioButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.runtime.withFrameNanos
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import com.example.benchmark.core.CandidateModel
import com.example.benchmark.core.ContourPoint
import com.example.benchmark.core.MatrixSlotItem
import com.example.benchmark.core.ModelRegistry
import com.example.benchmark.core.RunStatus
import com.example.data.BenchmarkRunEntity
import com.example.data.ModelAggregateStats
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.TextButton
import com.example.benchmark.core.MatrixAdmissionStatus
import com.example.benchmark.core.MatrixReadinessReport
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import kotlin.math.max
import kotlin.math.min

@Composable
fun SectionHeader(title: String, trailing: (@Composable () -> Unit)? = null) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .padding(vertical = 4.dp),
        horizontalArrangement = Arrangement.SpaceBetween,
        verticalAlignment = Alignment.CenterVertically
    ) {
        Text(
            text = title,
            style = MaterialTheme.typography.titleMedium,
            color = MaterialTheme.colorScheme.primary
        )
        trailing?.invoke()
    }
}

@Composable
fun InteractiveImagePreviewBox(
    bitmap: Bitmap,
    fixedPromptEnabled: Boolean,
    manualPointNorm: Pair<Float, Float>?,
    manualRoiNorm: RectF?,
    onPointTapped: (Float, Float) -> Unit,
    onRoiDragged: (RectF) -> Unit
) {
    var boxSize by remember { mutableStateOf(IntSize.Zero) }
    var dragStart by remember { mutableStateOf<Offset?>(null) }
    var dragCurrent by remember { mutableStateOf<Offset?>(null) }

    val aspect = (bitmap.width.toFloat() / bitmap.height.coerceAtLeast(1).toFloat()).coerceIn(0.6f, 2.2f)
    val imageBitmap = remember(bitmap) { bitmap.asImageBitmap() }

    Box(
        modifier = Modifier
            .fillMaxWidth()
            .aspectRatio(aspect)
            .clip(RoundedCornerShape(14.dp))
            .border(1.dp, MaterialTheme.colorScheme.outline, RoundedCornerShape(14.dp))
            .background(Color.Black)
            .onSizeChanged { boxSize = it }
            .pointerInput(fixedPromptEnabled, boxSize) {
                if (!fixedPromptEnabled || boxSize.width <= 0 || boxSize.height <= 0) return@pointerInput
                detectTapGestures { offset ->
                    val nx = (offset.x / boxSize.width.toFloat()).coerceIn(0.02f, 0.98f)
                    val ny = (offset.y / boxSize.height.toFloat()).coerceIn(0.02f, 0.98f)
                    onPointTapped(nx, ny)
                }
            }
            .pointerInput(fixedPromptEnabled, boxSize) {
                if (!fixedPromptEnabled || boxSize.width <= 0 || boxSize.height <= 0) return@pointerInput
                detectDragGestures(
                    onDragStart = { start ->
                        dragStart = start
                        dragCurrent = start
                    },
                    onDrag = { change, _ ->
                        change.consume()
                        dragCurrent = change.position
                    },
                    onDragEnd = {
                        val s = dragStart
                        val e = dragCurrent
                        if (s != null && e != null && boxSize.width > 0 && boxSize.height > 0) {
                            val left = (min(s.x, e.x) / boxSize.width).coerceIn(0.01f, 0.97f)
                            val top = (min(s.y, e.y) / boxSize.height).coerceIn(0.01f, 0.97f)
                            val right = (max(s.x, e.x) / boxSize.width).coerceIn(left + 0.04f, 0.99f)
                            val bottom = (max(s.y, e.y) / boxSize.height).coerceIn(top + 0.04f, 0.99f)
                            onRoiDragged(RectF(left, top, right, bottom))
                        }
                        dragStart = null
                        dragCurrent = null
                    },
                    onDragCancel = {
                        dragStart = null
                        dragCurrent = null
                    }
                )
            }
    ) {
        Image(
            bitmap = imageBitmap,
            contentDescription = "待测原始鱼获照片",
            modifier = Modifier.fillMaxSize(),
            contentScale = ContentScale.FillBounds
        )

        if (fixedPromptEnabled) {
            Canvas(modifier = Modifier.fillMaxSize()) {
                val roiToDraw = manualRoiNorm
                if (roiToDraw != null) {
                    drawRect(
                        color = Color(0xFFFFB74D),
                        topLeft = Offset(roiToDraw.left * size.width, roiToDraw.top * size.height),
                        size = Size(roiToDraw.width() * size.width, roiToDraw.height() * size.height),
                        style = Stroke(width = 4f)
                    )
                }
                val s = dragStart
                val c = dragCurrent
                if (s != null && c != null) {
                    drawRect(
                        color = Color(0xFF00D4FF),
                        topLeft = Offset(min(s.x, c.x), min(s.y, c.y)),
                        size = Size(kotlin.math.abs(c.x - s.x), kotlin.math.abs(c.y - s.y)),
                        style = Stroke(width = 4f)
                    )
                }
                val pt = manualPointNorm
                if (pt != null) {
                    val cx = pt.first * size.width
                    val cy = pt.second * size.height
                    drawCircle(color = Color.White, radius = 14f, center = Offset(cx, cy))
                    drawCircle(color = Color(0xFFFF5252), radius = 10f, center = Offset(cx, cy))
                }
            }
        }
    }
}

@Composable
fun ModelSelectionCard(
    model: CandidateModel,
    selected: Boolean,
    isLoadedInMemory: Boolean,
    onSelect: () -> Unit
) {
    val spec = ModelRegistry.specs.getValue(model)
    val sizeMb = String.format(Locale.US, "%.1f MiB", spec.totalSizeBytes / (1024.0 * 1024.0))
    val containerColor = if (selected) {
        MaterialTheme.colorScheme.primaryContainer.copy(alpha = 0.55f)
    } else {
        MaterialTheme.colorScheme.surface
    }
    val borderColor = if (selected) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.outline

    Surface(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(14.dp))
            .border(if (selected) 1.5.dp else 1.dp, borderColor, RoundedCornerShape(14.dp))
            .clickable(onClick = onSelect)
            .testTag("model_radio_${model.shortCode.lowercase().replace(" ", "_")}"),
        color = containerColor
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 12.dp, vertical = 10.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            RadioButton(selected = selected, onClick = onSelect)
            Spacer(modifier = Modifier.width(6.dp))
            Column(modifier = Modifier.weight(1f)) {
                Row(
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    Text(
                        text = "${model.shortCode} · ${model.displayName}",
                        style = MaterialTheme.typography.titleMedium,
                        color = MaterialTheme.colorScheme.onSurface
                    )
                    if (isLoadedInMemory) {
                        StatusBadge(
                            text = "已常驻",
                            container = MaterialTheme.colorScheme.secondaryContainer,
                            content = MaterialTheme.colorScheme.onSecondaryContainer
                        )
                    }
                }
                Spacer(modifier = Modifier.height(2.dp))
                Text(
                    text = "${spec.quantization} · $sizeMb · ${spec.inputResolution}",
                    style = MaterialTheme.typography.labelMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
                if (spec.isSaliencyModel) {
                    Text(
                        text = "提示: 通用显著性前景分割 (非鱼体专用语义模型)",
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.tertiary
                    )
                }
            }
        }
    }
}

@Composable
fun ContourResultDisplayCard(
    activeResult: ActiveDisplayResult?,
    selectedTab: MaskDisplayTab,
    onSelectTab: (MaskDisplayTab) -> Unit,
    onFirstFrameDrawn: (String, Long) -> Unit
) {
    Card(
        modifier = Modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
        shape = RoundedCornerShape(16.dp)
    ) {
        Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                MaskDisplayTab.entries.forEach { tab ->
                    FilterChip(
                        selected = selectedTab == tab,
                        onClick = { onSelectTab(tab) },
                        label = {
                            Text(
                                text = tab.label,
                                style = MaterialTheme.typography.labelSmall,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                        },
                        modifier = Modifier.weight(1f)
                    )
                }
            }

            if (activeResult == null) {
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(210.dp)
                        .clip(RoundedCornerShape(12.dp))
                        .background(MaterialTheme.colorScheme.surfaceVariant),
                    contentAlignment = Alignment.Center
                ) {
                    Column(
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.spacedBy(8.dp),
                        modifier = Modifier.padding(20.dp)
                    ) {
                        Icon(
                            imageVector = Icons.Outlined.Layers,
                            contentDescription = "等待分割输出",
                            tint = MaterialTheme.colorScheme.primary,
                            modifier = Modifier.size(34.dp)
                        )
                        Text(
                            text = "选择模型并点击“开始测试”，将在此绘制真实鱼体 Mask 与闭合轮廓",
                            style = MaterialTheme.typography.bodyMedium,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }
                }
            } else if (activeResult.status != RunStatus.SUCCESS) {
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(170.dp)
                        .clip(RoundedCornerShape(12.dp))
                        .background(MaterialTheme.colorScheme.errorContainer),
                    contentAlignment = Alignment.Center
                ) {
                    Column(
                        horizontalAlignment = Alignment.CenterHorizontally,
                        verticalArrangement = Arrangement.spacedBy(6.dp),
                        modifier = Modifier.padding(16.dp)
                    ) {
                        Icon(
                            imageVector = Icons.Default.ErrorOutline,
                            contentDescription = "测试失败",
                            tint = MaterialTheme.colorScheme.error
                        )
                        Text(
                            text = "${activeResult.model.shortCode} · ${activeResult.status.name}",
                            style = MaterialTheme.typography.titleMedium,
                            color = MaterialTheme.colorScheme.onErrorContainer
                        )
                        Text(
                            text = activeResult.errorMessage ?: "推理失败",
                            style = MaterialTheme.typography.bodyMedium,
                            color = MaterialTheme.colorScheme.onErrorContainer
                        )
                    }
                }
            } else {
                // Observe the exact frame when Compose renders the new contour result
                LaunchedEffect(activeResult.runId) {
                    withFrameNanos {
                        onFirstFrameDrawn(activeResult.runId, SystemClock.elapsedRealtimeNanos())
                    }
                }

                val displayBmp = when (selectedTab) {
                    MaskDisplayTab.OVERLAY -> activeResult.overlayBitmap
                    MaskDisplayTab.PROCESSED_MASK -> activeResult.processedMaskBitmap
                    MaskDisplayTab.RAW_MASK -> activeResult.originalMaskBitmap
                    MaskDisplayTab.CONTOUR_VECTOR -> null
                }

                val e = activeResult.latestEntity
                val aspect = (e.imageWidth.toFloat() / e.imageHeight.coerceAtLeast(1).toFloat()).coerceIn(0.6f, 2.2f)

                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .aspectRatio(aspect)
                        .clip(RoundedCornerShape(12.dp))
                        .background(Color(0xFF07111A))
                        .border(1.dp, MaterialTheme.colorScheme.outline, RoundedCornerShape(12.dp))
                ) {
                    if (selectedTab == MaskDisplayTab.CONTOUR_VECTOR || displayBmp == null) {
                        VectorContourGridCanvas(
                            points = activeResult.contourNormalized,
                            modifier = Modifier.fillMaxSize()
                        )
                    } else {
                        val imgBmp = remember(displayBmp) { displayBmp.asImageBitmap() }
                        Image(
                            bitmap = imgBmp,
                            contentDescription = "${activeResult.model.shortCode} 鱼体分割输出",
                            modifier = Modifier.fillMaxSize(),
                            contentScale = ContentScale.FillBounds
                        )
                    }
                }

                val segVisMs = e.segmentToContourVisibleMs
                val badgeColors = when {
                    segVisMs <= 1000.0 -> MaterialTheme.colorScheme.secondaryContainer to MaterialTheme.colorScheme.onSecondaryContainer
                    segVisMs <= 2000.0 -> MaterialTheme.colorScheme.primaryContainer to MaterialTheme.colorScheme.onPrimaryContainer
                    else -> MaterialTheme.colorScheme.errorContainer to MaterialTheme.colorScheme.onErrorContainer
                }
                val targetVerdict = when {
                    segVisMs <= 1000.0 -> "理想达标 (≤1000ms)"
                    segVisMs <= 2000.0 -> "可接受达标 (≤2000ms)"
                    else -> "未达标 (>2000ms)"
                }

                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    StatusBadge(
                        text = targetVerdict,
                        container = badgeColors.first,
                        content = badgeColors.second
                    )
                    Text(
                        text = "点数:${e.contourPointCount} · 面积:${String.format(Locale.US, "%.1f%%", e.maskAreaRatio * 100)} · 最大连通:${String.format(Locale.US, "%.0f%%", e.largestComponentRatio * 100)}",
                        style = MaterialTheme.typography.labelMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant
                    )
                }
                val refInfo = if (e.referenceIou != null && e.referenceDice != null) {
                    val f1Part = e.referenceBoundaryF1?.let { " · F1:${String.format(Locale.US, "%.3f", it)}" } ?: ""
                    "IoU:${String.format(Locale.US, "%.3f", e.referenceIou)} · Dice:${String.format(Locale.US, "%.3f", e.referenceDice)}$f1Part"
                } else {
                    "参考Mask: 无"
                }
                Text(
                    text = "ROI:${e.roiConfirmationStatus} · 包含:${if (e.promptContainment) "YES" else "NO"} · 闭合:${if (e.contourClosure) "YES" else "NO"} · $refInfo",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.primary
                )
                Text(
                    text = "Roughness:${String.format(Locale.US, "%.2f", e.boundaryRoughness)} · Curvature:${String.format(Locale.US, "%.2f", e.curvatureVariation)} · Compactness:${String.format(Locale.US, "%.2f", e.compactness)} · Smoothness:${String.format(Locale.US, "%.2f", e.boundarySmoothness)}",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }
        }
    }
}

@Composable
private fun VectorContourGridCanvas(
    points: List<ContourPoint>,
    modifier: Modifier = Modifier
) {
    Canvas(modifier = modifier) {
        val cols = 12
        val rows = 8
        val gridColor = Color(0xFF173044)
        for (i in 1 until cols) {
            val x = size.width * i / cols
            drawLine(gridColor, Offset(x, 0f), Offset(x, size.height), strokeWidth = 1f)
        }
        for (j in 1 until rows) {
            val y = size.height * j / rows
            drawLine(gridColor, Offset(0f, y), Offset(size.width, y), strokeWidth = 1f)
        }

        if (points.size >= 3) {
            val path = Path()
            points.forEachIndexed { idx, pt ->
                val px = pt.x * size.width
                val py = pt.y * size.height
                if (idx == 0) path.moveTo(px, py) else path.lineTo(px, py)
            }
            path.close()
            drawPath(
                path = path,
                color = Color(0x3300D4FF)
            )
            drawPath(
                path = path,
                color = Color(0xFF18E299),
                style = Stroke(width = 4.5f, cap = StrokeCap.Round, join = StrokeJoin.Round)
            )
            points.forEach { pt ->
                drawCircle(
                    color = Color(0xFF00D4FF),
                    radius = 3.5f,
                    center = Offset(pt.x * size.width, pt.y * size.height)
                )
            }
        }
    }
}

@Composable
fun TelemetryDashboardCard(entity: BenchmarkRunEntity) {
    Card(
        modifier = Modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
        shape = RoundedCornerShape(16.dp)
    ) {
        Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = "${entity.modelShortCode} · ${if (entity.isColdModelRun) "冷模型" else "热模型"} · ${entity.actualBackend}",
                    style = MaterialTheme.typography.titleMedium
                )
                StatusBadge(
                    text = entity.status,
                    container = if (entity.status == "SUCCESS") MaterialTheme.colorScheme.secondaryContainer else MaterialTheme.colorScheme.errorContainer,
                    content = if (entity.status == "SUCCESS") MaterialTheme.colorScheme.onSecondaryContainer else MaterialTheme.colorScheme.onErrorContainer
                )
            }

            // Primary KPI row
            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                KpiMiniTile(
                    label = "分割→轮廓可见",
                    value = "${fmt1(entity.segmentToContourVisibleMs)} ms",
                    modifier = Modifier.weight(1f)
                )
                KpiMiniTile(
                    label = "端到端 E2E",
                    value = "${fmt1(entity.fullTestE2eMs)} ms",
                    modifier = Modifier.weight(1f)
                )
                KpiMiniTile(
                    label = "App PSS 峰值",
                    value = "${fmt1(entity.appPssPeakMb)} MB",
                    modifier = Modifier.weight(1f)
                )
            }

            HorizontalDivider(color = MaterialTheme.colorScheme.outline.copy(alpha = 0.4f))

            // Stage timings breakdown
            Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                TimingLine("T01 模型初始化 (MODEL_INIT_MS)", entity.modelInitMs)
                TimingLine("T02 解码与方向校正", entity.preprocessDecodeMs)
                TimingLine("T03 鱼体 Detector (${entity.promptSource})", entity.detectorMs)
                TimingLine("T04 Prompt / ROI 生成", entity.promptGenerationMs)
                TimingLine("T05a 分割预处理", entity.segmentPreprocessMs)
                TimingLine("T05b 分割纯推理 (SEGMENT_INFERENCE_MS)", entity.segmentInferenceMs)
                if (entity.encoderExecMs != null) {
                    TimingLine("  ├─ EdgeSAM Encoder Exec", entity.encoderExecMs)
                    TimingLine("  ├─ EdgeSAM Encoder Read", entity.encoderOutputReadMs ?: 0.0)
                    TimingLine("  ├─ EdgeSAM Decoder Exec", entity.decoderExecMs ?: 0.0)
                    TimingLine("  └─ EdgeSAM Decoder Read", entity.decoderOutputReadMs ?: 0.0)
                }
                TimingLine("T06 Mask 恢复与后处理", entity.maskPostprocessMs)
                TimingLine("T07 闭合轮廓生成", entity.contourGenerationMs)
                TimingLine("T08 首帧绘制观测 (VSYNC)", entity.uiFirstFrameDrawMs)
                if (entity.modelReleaseMs > 0.0) {
                    TimingLine("模型释放耗时 (MODEL_RELEASE_MS)", entity.modelReleaseMs)
                }
            }

            HorizontalDivider(color = MaterialTheme.colorScheme.outline.copy(alpha = 0.4f))

            // Memory & thermal strip
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Text(
                    text = "Java ${fmt1(entity.javaHeapPeakMb)}MB · Native ${fmt1(entity.nativeHeapPeakMb)}MB · PrivDirty ${fmt1(entity.totalPrivateDirtyPeakMb)}MB (Native ${fmt1(entity.nativePrivateDirtyPeakMb)}MB)",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
                Text(
                    text = "电量 ${entity.batteryLevelPct}% · ${entity.batteryTempCelsius}°C · ${entity.thermalStatus}",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }
            Text(
                text = "协议:${entity.comparisonMode} · ROI:${entity.roiSource}/${entity.roiConfirmationStatus} · 矩阵:${entity.matrixAdmissionStatus}",
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
            Text(
                text = "Detector:${entity.detectorStatus.ifBlank { entity.promptSource }} · 几何:${entity.roiGeometryMode} · 生命周期:${entity.modelSessionLifecycleId} (Alive=${entity.ledgerSessionsAlive}) · 健康:${entity.postErrorModelState}",
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
            Text(
                text = "PSS 轨迹: 加载前 ${fmt1(entity.appPssBeforeLoadMb)}MB → 加载后 ${fmt1(entity.appPssAfterLoadMb)}MB → 峰值 ${fmt1(entity.appPssPeakMb)}MB" +
                    if (entity.appPssAfterReleaseMb > 0.0) " → 释放后 ${fmt1(entity.appPssAfterReleaseMb)}MB" else "",
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.primary
            )
        }
    }
}

@Composable
private fun KpiMiniTile(label: String, value: String, modifier: Modifier = Modifier) {
    Surface(
        modifier = modifier,
        color = MaterialTheme.colorScheme.surfaceVariant,
        shape = RoundedCornerShape(10.dp)
    ) {
        Column(modifier = Modifier.padding(horizontal = 8.dp, vertical = 8.dp)) {
            Text(
                text = label,
                style = MaterialTheme.typography.labelSmall,
                color = MaterialTheme.colorScheme.onSurfaceVariant,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
            Spacer(modifier = Modifier.height(2.dp))
            Text(
                text = value,
                style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.Bold),
                color = MaterialTheme.colorScheme.onSurface
            )
        }
    }
}

@Composable
private fun TimingLine(label: String, ms: Double) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween
    ) {
        Text(
            text = label,
            style = MaterialTheme.typography.bodyMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            modifier = Modifier.weight(1f),
            maxLines = 1,
            overflow = TextOverflow.Ellipsis
        )
        Text(
            text = "${fmt1(ms)} ms",
            style = MaterialTheme.typography.labelMedium,
            color = MaterialTheme.colorScheme.onSurface
        )
    }
}

@Composable
fun SummaryComparisonCard(summaries: List<ModelAggregateStats>) {
    Card(
        modifier = Modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surface),
        shape = RoundedCornerShape(16.dp)
    ) {
        Column(modifier = Modifier.padding(14.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Text(
                text = "分模型 P50 / P90 汇总 (仅计入成功样本，冷/热与后端独立统计)",
                style = MaterialTheme.typography.labelMedium,
                color = MaterialTheme.colorScheme.onSurfaceVariant
            )
            summaries.forEach { s ->
                Surface(
                    modifier = Modifier.fillMaxWidth(),
                    color = MaterialTheme.colorScheme.surfaceVariant,
                    shape = RoundedCornerShape(10.dp)
                ) {
                    Column(modifier = Modifier.padding(10.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.SpaceBetween
                        ) {
                            Text(
                                text = "${s.modelShortCode} · ${if (s.isColdModelRun) "冷启动" else "热运行"} · ${s.requestedBackend.uppercase()}",
                                style = MaterialTheme.typography.titleMedium
                            )
                            Text(
                                text = "成功 ${s.successRuns}/${s.totalRuns}",
                                style = MaterialTheme.typography.labelMedium,
                                color = if (s.failedRuns == 0) MaterialTheme.colorScheme.secondary else MaterialTheme.colorScheme.error
                            )
                        }
                        Text(
                            text = "分割→可见 P50: ${fmt1(s.p50SegToVisibleMs)}ms | P90: ${fmt1(s.p90SegToVisibleMs)}ms | Max: ${fmt1(s.maxSegToVisibleMs)}ms",
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurface
                        )
                        Text(
                            text = "E2E P50: ${fmt1(s.p50E2eMs)}ms | 初始化均值: ${fmt1(s.meanInitMs)}ms | 峰值PSS: ${fmt1(s.peakPssMb)}MB",
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                    }
                }
            }
        }
    }
}

@Composable
fun HistoryRunRowCard(
    run: BenchmarkRunEntity,
    isActive: Boolean,
    onClick: () -> Unit
) {
    val timeFmt = remember { SimpleDateFormat("HH:mm:ss", Locale.getDefault()) }
    Surface(
        modifier = Modifier
            .fillMaxWidth()
            .clip(RoundedCornerShape(12.dp))
            .border(
                width = if (isActive) 1.5.dp else 1.dp,
                color = if (isActive) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.outline.copy(alpha = 0.6f),
                shape = RoundedCornerShape(12.dp)
            )
            .clickable(onClick = onClick),
        color = MaterialTheme.colorScheme.surface
    ) {
        Row(
            modifier = Modifier.padding(12.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Icon(
                imageVector = if (run.status == "SUCCESS") Icons.Default.CheckCircle else Icons.Default.ErrorOutline,
                contentDescription = run.status,
                tint = if (run.status == "SUCCESS") MaterialTheme.colorScheme.secondary else MaterialTheme.colorScheme.error,
                modifier = Modifier.size(20.dp)
            )
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = "${run.modelShortCode} (${if (run.isColdModelRun) "冷" else "热"} · ${run.actualBackend}) · ${run.imageDisplayName}",
                    style = MaterialTheme.typography.bodyMedium.copy(fontWeight = FontWeight.SemiBold),
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
                Text(
                    text = "${timeFmt.format(Date(run.createdAtEpochMs))} · 分割→可见 ${fmt1(run.segmentToContourVisibleMs)}ms · E2E ${fmt1(run.fullTestE2eMs)}ms · PSS ${fmt1(run.appPssPeakMb)}MB",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ModelRegistryBottomSheet(onDismiss: () -> Unit) {
    ModalBottomSheet(onDismissRequest = onDismiss) {
        LazyColumn(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 16.dp, vertical = 8.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            item {
                Text(
                    text = "P0 模型资源准入与校验清单",
                    style = MaterialTheme.typography.titleLarge
                )
                Text(
                    text = "所有权重均已内置于 APK assets/models/ 并通过 SHA-256 校验，100% 离线执行。",
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
            }
            items(ModelRegistry.allSpecs()) { spec ->
                Card(
                    colors = CardDefaults.cardColors(containerColor = MaterialTheme.colorScheme.surfaceVariant),
                    shape = RoundedCornerShape(14.dp)
                ) {
                    Column(
                        modifier = Modifier.padding(12.dp),
                        verticalArrangement = Arrangement.spacedBy(4.dp)
                    ) {
                        Text(
                            text = "${spec.model.shortCode}: ${spec.version}",
                            style = MaterialTheme.typography.titleMedium
                        )
                        Text(
                            text = "来源: ${spec.sourceOrigin} (${spec.commitOrRelease})",
                            style = MaterialTheme.typography.bodyMedium
                        )
                        Text(
                            text = "输入/输出: ${spec.inputTensors} -> ${spec.outputTensors}",
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                        Text(
                            text = "预处理: ${spec.preprocessingSpec}",
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.onSurfaceVariant
                        )
                        Text(
                            text = "运行时: ${spec.runtimeEngine}",
                            style = MaterialTheme.typography.labelSmall
                        )
                        spec.sha256ByAsset.forEach { (asset, hash) ->
                            Text(
                                text = "$asset SHA256: ${hash.take(18)}...",
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.primary
                            )
                        }
                        Text(
                            text = "授权: ${spec.licenseName} — ${spec.licenseScope}",
                            style = MaterialTheme.typography.labelSmall,
                            color = MaterialTheme.colorScheme.tertiary
                        )
                    }
                }
            }
            item { Spacer(modifier = Modifier.height(24.dp)) }
        }
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun TestMatrixBottomSheet(
    slots: List<MatrixSlotItem>,
    readiness: MatrixReadinessReport,
    onPickSlotPhoto: (String) -> Unit,
    onEditSlotRoi: (String) -> Unit,
    onPickBatchFill: () -> Unit,
    onSeedSampleSlots: () -> Unit,
    onDismiss: () -> Unit
) {
    val bannerContainer = when (readiness.admissionStatus) {
        MatrixAdmissionStatus.FULL_MATRIX -> if (readiness.fullMatrixPassEligible) {
            MaterialTheme.colorScheme.secondaryContainer
        } else {
            MaterialTheme.colorScheme.primaryContainer
        }
        MatrixAdmissionStatus.PARTIAL_MATRIX -> MaterialTheme.colorScheme.primaryContainer
        MatrixAdmissionStatus.EMPTY_FORBIDDEN,
        MatrixAdmissionStatus.DUPLICATE_SHA_FORBIDDEN -> MaterialTheme.colorScheme.errorContainer
    }
    val bannerContent = when (readiness.admissionStatus) {
        MatrixAdmissionStatus.FULL_MATRIX -> if (readiness.fullMatrixPassEligible) {
            MaterialTheme.colorScheme.onSecondaryContainer
        } else {
            MaterialTheme.colorScheme.onPrimaryContainer
        }
        MatrixAdmissionStatus.PARTIAL_MATRIX -> MaterialTheme.colorScheme.onPrimaryContainer
        MatrixAdmissionStatus.EMPTY_FORBIDDEN,
        MatrixAdmissionStatus.DUPLICATE_SHA_FORBIDDEN -> MaterialTheme.colorScheme.onErrorContainer
    }

    ModalBottomSheet(onDismissRequest = onDismiss) {
        LazyColumn(
            modifier = Modifier
                .fillMaxWidth()
                .padding(horizontal = 16.dp, vertical = 8.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            item {
                Text(
                    text = "5类测试矩阵配置 (${readiness.assignedSlots}/${readiness.totalSlots} 槽位 · ${readiness.admissionStatus.label})",
                    style = MaterialTheme.typography.titleLarge
                )
                Text(
                    text = "每类 2 个槽位；必须使用 10 张唯一相册图片并人工确认 ROI 后才允许标记 FULL_MATRIX_PASS。",
                    style = MaterialTheme.typography.bodyMedium,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
                Spacer(modifier = Modifier.height(6.dp))
                Surface(
                    color = bannerContainer,
                    shape = RoundedCornerShape(12.dp),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Column(modifier = Modifier.padding(10.dp), verticalArrangement = Arrangement.spacedBy(3.dp)) {
                        Text(
                            text = "准入状态: ${readiness.admissionStatus.label} (${readiness.verdictTag}) · 唯一SHA: ${readiness.uniqueShaCount}/${readiness.totalSlots}",
                            style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                            color = bannerContent
                        )
                        Text(
                            text = "来源统计: 相册 ${readiness.customGalleryCount} · 示例 ${readiness.bundledSampleCount} · 已确认ROI ${readiness.verifiedRoiCount}/${readiness.assignedSlots}",
                            style = MaterialTheme.typography.labelSmall,
                            color = bannerContent
                        )
                        if (readiness.blockingReason != null) {
                            Text(
                                text = readiness.blockingReason,
                                style = MaterialTheme.typography.labelSmall,
                                color = bannerContent
                            )
                        }
                    }
                }
                Spacer(modifier = Modifier.height(8.dp))
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    Button(
                        onClick = onPickBatchFill,
                        modifier = Modifier.weight(1f)
                    ) {
                        Text("批量导入(最多10张)")
                    }
                    OutlinedButton(
                        onClick = onSeedSampleSlots,
                        modifier = Modifier.weight(1f)
                    ) {
                        Text("示例填充(2/10)")
                    }
                }
            }

            items(slots, key = { it.slotId }) { slot ->
                Surface(
                    color = MaterialTheme.colorScheme.surfaceVariant,
                    shape = RoundedCornerShape(12.dp),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.SpaceBetween
                        ) {
                            Column(modifier = Modifier.weight(1f)) {
                                Text(
                                    text = "${slot.category.label} · ${slot.slotId.takeLast(1)}",
                                    style = MaterialTheme.typography.titleMedium
                                )
                                Text(
                                    text = slot.image?.let {
                                        "${it.displayName} (${it.width}×${it.height} · ${slot.imageSourceType})"
                                    } ?: "未指派图片",
                                    style = MaterialTheme.typography.labelSmall,
                                    color = if (slot.image != null) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurfaceVariant,
                                    maxLines = 1,
                                    overflow = TextOverflow.Ellipsis
                                )
                            }
                            if (slot.image != null) {
                                StatusBadge(
                                    text = slot.roiConfirmationStatus,
                                    container = if (slot.roiVerifiedByUser) MaterialTheme.colorScheme.secondaryContainer else MaterialTheme.colorScheme.errorContainer,
                                    content = if (slot.roiVerifiedByUser) MaterialTheme.colorScheme.onSecondaryContainer else MaterialTheme.colorScheme.onErrorContainer
                                )
                            }
                        }

                        if (slot.image != null) {
                            val r = slot.controlRoiNorm
                            Text(
                                text = "ROI:[${String.format(Locale.US, "%.2f,%.2f,%.2f,%.2f", r.left, r.top, r.right, r.bottom)}] · Pt:(${String.format(Locale.US, "%.2f,%.2f", slot.controlPointNorm.first, slot.controlPointNorm.second)}) · 来源:${slot.roiSource}",
                                style = MaterialTheme.typography.labelSmall,
                                color = MaterialTheme.colorScheme.onSurfaceVariant
                            )
                        }

                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            OutlinedButton(
                                onClick = { onPickSlotPhoto(slot.slotId) },
                                modifier = Modifier.weight(1f)
                            ) {
                                Text(if (slot.image == null) "选图" else "更换图片")
                            }
                            if (slot.image != null) {
                                Button(
                                    onClick = { onEditSlotRoi(slot.slotId) },
                                    modifier = Modifier
                                        .weight(1f)
                                        .testTag("edit_roi_${slot.slotId}")
                                ) {
                                    Text("调ROI/确认")
                                }
                            }
                        }
                    }
                }
            }
            item { Spacer(modifier = Modifier.height(24.dp)) }
        }
    }
}

@Composable
fun MatrixSlotRoiEditorDialog(
    slot: MatrixSlotItem,
    onSaveAndConfirm: (RectF, Pair<Float, Float>) -> Unit,
    onDismiss: () -> Unit
) {
    val img = slot.image ?: return
    var draftRoi by remember(slot.slotId, img.sha256) { mutableStateOf(RectF(slot.controlRoiNorm)) }
    var draftPt by remember(slot.slotId, img.sha256) { mutableStateOf(slot.controlPointNorm) }

    AlertDialog(
        onDismissRequest = onDismiss,
        title = {
            Text(
                text = "人工确认 ROI · ${slot.slotId}",
                style = MaterialTheme.typography.titleMedium
            )
        },
        text = {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text(
                    text = "${img.displayName} — 拖动框选鱼体外接 ROI，点击设置正向提示点，确认后三模型将严格共享该坐标。",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.onSurfaceVariant
                )
                InteractiveImagePreviewBox(
                    bitmap = img.bitmap,
                    fixedPromptEnabled = true,
                    manualPointNorm = draftPt,
                    manualRoiNorm = draftRoi,
                    onPointTapped = { nx, ny -> draftPt = Pair(nx, ny) },
                    onRoiDragged = { roi ->
                        draftRoi = RectF(roi)
                        draftPt = Pair(roi.centerX(), roi.centerY())
                    }
                )
                Text(
                    text = "当前框:[${String.format(Locale.US, "%.2f,%.2f,%.2f,%.2f", draftRoi.left, draftRoi.top, draftRoi.right, draftRoi.bottom)}] · 点:(${String.format(Locale.US, "%.2f,%.2f", draftPt.first, draftPt.second)})",
                    style = MaterialTheme.typography.labelSmall,
                    color = MaterialTheme.colorScheme.primary
                )
            }
        },
        confirmButton = {
            Button(
                onClick = { onSaveAndConfirm(draftRoi, draftPt) },
                modifier = Modifier.testTag("save_slot_roi_button")
            ) {
                Text("保存并确认 ROI")
            }
        },
        dismissButton = {
            TextButton(onClick = onDismiss) {
                Text("取消")
            }
        }
    )
}

@Composable
fun StatusBadge(text: String, container: Color, content: Color) {
    Surface(
        color = container,
        shape = CircleShape
    ) {
        Text(
            text = text,
            color = content,
            style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.SemiBold),
            modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp)
        )
    }
}

private fun fmt1(v: Double): String = String.format(Locale.US, "%.1f", v)
