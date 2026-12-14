package com.example.data

import android.content.Context
import androidx.room.Database
import androidx.room.Room
import androidx.room.RoomDatabase
import androidx.room.migration.Migration
import androidx.sqlite.db.SupportSQLiteDatabase

@Database(entities = [BenchmarkRunEntity::class], version = 2, exportSchema = false)
abstract class BenchmarkDatabase : RoomDatabase() {
    abstract fun benchmarkDao(): BenchmarkDao

    companion object {
        @Volatile
        private var INSTANCE: BenchmarkDatabase? = null

        val MIGRATION_1_2 = object : Migration(1, 2) {
            override fun migrate(db: SupportSQLiteDatabase) {
                db.execSQL("ALTER TABLE benchmark_runs ADD COLUMN comparisonMode TEXT NOT NULL DEFAULT 'STANDARD'")
                db.execSQL("ALTER TABLE benchmark_runs ADD COLUMN comparisonGroupId TEXT NOT NULL DEFAULT ''")
                db.execSQL("ALTER TABLE benchmark_runs ADD COLUMN detectorRunId TEXT NOT NULL DEFAULT ''")
                db.execSQL("ALTER TABLE benchmark_runs ADD COLUMN detectorStatus TEXT NOT NULL DEFAULT ''")
                db.execSQL("ALTER TABLE benchmark_runs ADD COLUMN roiNormString TEXT NOT NULL DEFAULT ''")
                db.execSQL("ALTER TABLE benchmark_runs ADD COLUMN promptPointString TEXT NOT NULL DEFAULT ''")
                db.execSQL("ALTER TABLE benchmark_runs ADD COLUMN roiGeometryMode TEXT NOT NULL DEFAULT 'NA'")
                db.execSQL("ALTER TABLE benchmark_runs ADD COLUMN matrixCategory TEXT NOT NULL DEFAULT ''")
                db.execSQL("ALTER TABLE benchmark_runs ADD COLUMN nativePrivateDirtyPeakMb REAL NOT NULL DEFAULT 0.0")
                db.execSQL("ALTER TABLE benchmark_runs ADD COLUMN totalPrivateDirtyPeakMb REAL NOT NULL DEFAULT 0.0")
                db.execSQL("ALTER TABLE benchmark_runs ADD COLUMN largestComponentRatio REAL NOT NULL DEFAULT 0.0")
                db.execSQL("ALTER TABLE benchmark_runs ADD COLUMN promptContainment INTEGER NOT NULL DEFAULT 0")
                db.execSQL("ALTER TABLE benchmark_runs ADD COLUMN contourClosure INTEGER NOT NULL DEFAULT 0")
                db.execSQL("ALTER TABLE benchmark_runs ADD COLUMN boundarySmoothness REAL NOT NULL DEFAULT 0.0")
                db.execSQL("ALTER TABLE benchmark_runs ADD COLUMN referenceIou REAL DEFAULT NULL")
                db.execSQL("ALTER TABLE benchmark_runs ADD COLUMN referenceDice REAL DEFAULT NULL")
                db.execSQL("ALTER TABLE benchmark_runs ADD COLUMN referenceBoundaryF1 REAL DEFAULT NULL")
                db.execSQL("ALTER TABLE benchmark_runs ADD COLUMN postErrorModelState TEXT NOT NULL DEFAULT 'HEALTHY'")
            }
        }

        fun getInstance(context: Context): BenchmarkDatabase {
            return INSTANCE ?: synchronized(this) {
                INSTANCE ?: Room.databaseBuilder(
                    context.applicationContext,
                    BenchmarkDatabase::class.java,
                    "fish_seg_benchmark.db"
                )
                    .addMigrations(MIGRATION_1_2)
                    .build()
                    .also { INSTANCE = it }
            }
        }
    }
}
