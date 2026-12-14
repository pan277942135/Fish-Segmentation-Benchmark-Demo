package com.example.data

import androidx.room.Dao
import androidx.room.Insert
import androidx.room.OnConflictStrategy
import androidx.room.Query
import kotlinx.coroutines.flow.Flow

@Dao
interface BenchmarkDao {
    @Query("SELECT * FROM benchmark_runs ORDER BY createdAtEpochMs DESC")
    fun observeAllRuns(): Flow<List<BenchmarkRunEntity>>

    @Query("SELECT * FROM benchmark_runs ORDER BY createdAtEpochMs ASC")
    suspend fun getAllRunsChronological(): List<BenchmarkRunEntity>

    @Insert(onConflict = OnConflictStrategy.REPLACE)
    suspend fun insertRun(run: BenchmarkRunEntity)

    @Query(
        "UPDATE benchmark_runs SET uiFirstFrameDrawMs = :uiDrawMs, " +
            "segmentToContourVisibleMs = :segToVisibleMs, " +
            "fullTestE2eMs = :e2eMs WHERE runId = :runId"
    )
    suspend fun updateDrawObservation(
        runId: String,
        uiDrawMs: Double,
        segToVisibleMs: Double,
        e2eMs: Double
    )

    @Query("UPDATE benchmark_runs SET modelReleaseMs = :releaseMs, appPssAfterReleaseMb = :pssAfterReleaseMb WHERE runId = :runId")
    suspend fun updateReleaseMetrics(
        runId: String,
        releaseMs: Double,
        pssAfterReleaseMb: Double
    )

    @Query("DELETE FROM benchmark_runs")
    suspend fun deleteAllRuns()
}
