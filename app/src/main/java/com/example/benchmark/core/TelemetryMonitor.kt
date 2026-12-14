package com.example.benchmark.core

import android.app.ActivityManager
import android.content.Context
import android.content.Intent
import android.content.IntentFilter
import android.os.BatteryManager
import android.os.Build
import android.os.Debug
import android.os.PowerManager
import android.os.SystemClock
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import java.util.Collections

class TelemetryMonitor(private val context: Context) {

    fun nowNs(): Long = SystemClock.elapsedRealtimeNanos()

    fun elapsedMs(startNs: Long, endNs: Long = nowNs()): Double {
        return ((endNs - startNs).coerceAtLeast(0L)) / 1_000_000.0
    }

    fun captureSample(phase: String, originNs: Long): MemorySample {
        val rt = Runtime.getRuntime()
        val javaHeapUsedMb = (rt.totalMemory() - rt.freeMemory()) / (1024.0 * 1024.0)
        val nativeHeapAllocMb = Debug.getNativeHeapAllocatedSize() / (1024.0 * 1024.0)
        val nativeHeapSizeMb = Debug.getNativeHeapSize() / (1024.0 * 1024.0)

        var totalPssMb = 0.0
        var totalPrivDirtyMb = 0.0
        var nativePrivDirtyMb = 0.0
        var dalvikPrivDirtyMb = 0.0

        try {
            val memInfo = Debug.MemoryInfo()
            Debug.getMemoryInfo(memInfo)
            totalPssMb = memInfo.totalPss / 1024.0
            totalPrivDirtyMb = memInfo.totalPrivateDirty / 1024.0
            nativePrivDirtyMb = memInfo.nativePrivateDirty / 1024.0
            dalvikPrivDirtyMb = memInfo.dalvikPrivateDirty / 1024.0
        } catch (_: Throwable) {
            totalPssMb = try {
                Debug.getPss() / 1024.0
            } catch (_: Throwable) {
                0.0
            }
        }

        val sysAvailMb = readSystemAvailMb()

        return MemorySample(
            timestampOffsetMs = ((nowNs() - originNs).coerceAtLeast(0L)) / 1_000_000L,
            phase = phase,
            javaHeapUsedMb = javaHeapUsedMb,
            nativeHeapAllocatedMb = nativeHeapAllocMb,
            nativeHeapSizeMb = nativeHeapSizeMb,
            appPssMb = totalPssMb,
            appPrivateDirtyMb = totalPrivDirtyMb,
            nativePrivateDirtyMb = nativePrivDirtyMb,
            dalvikPrivateDirtyMb = dalvikPrivDirtyMb,
            systemAvailMb = sysAvailMb
        )
    }

    private fun readSystemAvailMb(): Double {
        return try {
            val am = context.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager
            if (am != null) {
                val info = ActivityManager.MemoryInfo()
                am.getMemoryInfo(info)
                info.availMem / (1024.0 * 1024.0)
            } else 0.0
        } catch (_: Throwable) {
            0.0
        }
    }

    fun readBatteryAndThermal(): Triple<Int, Float, String> {
        var levelPct = -1
        var tempC = -1f
        try {
            val intent = context.registerReceiver(null, IntentFilter(Intent.ACTION_BATTERY_CHANGED))
            if (intent != null) {
                val level = intent.getIntExtra(BatteryManager.EXTRA_LEVEL, -1)
                val scale = intent.getIntExtra(BatteryManager.EXTRA_SCALE, 100)
                if (level >= 0 && scale > 0) {
                    levelPct = (level * 100) / scale
                }
                val tempTenths = intent.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, -1)
                if (tempTenths >= 0) {
                    tempC = tempTenths / 10f
                }
            }
        } catch (_: Throwable) {
        }

        val thermalStr = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            try {
                val pm = context.getSystemService(Context.POWER_SERVICE) as? PowerManager
                when (pm?.currentThermalStatus) {
                    PowerManager.THERMAL_STATUS_NONE -> "NONE"
                    PowerManager.THERMAL_STATUS_LIGHT -> "LIGHT"
                    PowerManager.THERMAL_STATUS_MODERATE -> "MODERATE"
                    PowerManager.THERMAL_STATUS_SEVERE -> "SEVERE_THROTTLING"
                    PowerManager.THERMAL_STATUS_CRITICAL -> "CRITICAL_THROTTLING"
                    PowerManager.THERMAL_STATUS_EMERGENCY -> "EMERGENCY"
                    PowerManager.THERMAL_STATUS_SHUTDOWN -> "SHUTDOWN"
                    else -> "UNKNOWN"
                }
            } catch (_: Throwable) {
                "UNAVAILABLE"
            }
        } else {
            "API_BELOW_29"
        }

        return Triple(levelPct, tempC, thermalStr)
    }

    fun startInferenceSampling(
        scope: CoroutineScope,
        originNs: Long,
        intervalMs: Long = 50L
    ): Pair<MutableList<MemorySample>, Job> {
        val list = Collections.synchronizedList(mutableListOf<MemorySample>())
        val job = scope.launch(kotlinx.coroutines.Dispatchers.Default) {
            while (isActive) {
                list.add(captureSample("INFERENCE_TICK", originNs))
                delay(intervalMs)
            }
        }
        return list to job
    }
}
