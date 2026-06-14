"""
Feature Engineering Pipeline

This module creates statistical lookup tables and global fallback values
from historical training data. These features are used to enhance demand
prediction models.

Functions:
    - add_time_features: Extract hour, minute, and time slot from timestamp
    - calculate_trend: Compute linear trend (slope) for demand over time
    - build_statistics: Generate all statistical lookup tables
    - save_statistics: Persist statistics to JSON file
"""

import json
import os
from typing import Dict, Tuple, Any

import numpy as np
import pandas as pd

from config import (
    TRAINING_DATA_PATH,
    HISTORY_CUTOFF_DAY,
    SLOTS_PER_HOUR,
    MINUTES_PER_SLOT,
    GEOHASH_PRECISION,
    STATS_ROUNDING,
    TREND_ROUNDING,
    DAYTIME_HOUR_START,
    DAYTIME_HOUR_END,
)


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract time-based features from timestamp column.
    
    Converts HH:MM timestamp format into:
    - hour: Hour of day (0-23)
    - minute: Minute of hour (0-59)
    - time_slot: 15-minute time slot index (0-95)
    
    Args:
        df: DataFrame with 'timestamp' column in HH:MM format
        
    Returns:
        DataFrame with added time features (hour, minute, time_slot)
    """
    time_parts = df["timestamp"].str.split(":", expand=True)
    df = df.copy()
    df["hour"] = time_parts[0].astype(int)
    df["minute"] = time_parts[1].astype(int)
    df["time_slot"] = df["hour"] * SLOTS_PER_HOUR + df["minute"] // MINUTES_PER_SLOT
    
    return df


def calculate_trend(group: pd.DataFrame) -> float:
    """
    Calculate linear trend (slope) of demand over time using OLS.
    
    Uses centered X values to avoid numerical issues:
    slope = Σ(x_centered * (y - y_mean)) / Σ(x_centered²)
    
    Args:
        group: DataFrame with 'day' and 'demand' columns
        
    Returns:
        Slope (trend) value, or 0.0 if insufficient data
    """
    x = group["day"].to_numpy(dtype=float)
    y = group["demand"].to_numpy(dtype=float)

    if len(x) < 2:
        return 0.0

    x_centered = x - x.mean()
    denominator = np.sum(x_centered ** 2)

    if denominator == 0:
        return 0.0

    numerator = np.sum(x_centered * (y - y.mean()))
    return float(numerator / denominator)


def build_statistics(history: pd.DataFrame) -> Dict[str, Any]:
    """
    Build comprehensive statistical lookup tables from historical data.
    
    Computes aggregations by:
    - Single dimensions: geohash, time_slot, day_of_week
    - Two-way: geohash+dow, geohash+time_slot, dow+time_slot
    - Three-way: geohash+dow+time_slot
    
    Args:
        history: DataFrame with historical demand data
        
    Returns:
        Dictionary containing all computed statistics
    """
    print("Building statistical lookup tables...")
    
    # =========================================================================
    # GEOHASH STATISTICS
    # =========================================================================
    print("  - Geohash statistics...")
    
    geo_mean = (
        history.groupby(f"geohash{GEOHASH_PRECISION}")["demand"]
        .mean()
        .round(STATS_ROUNDING)
        .to_dict()
    )

    geo_mean_daytime = (
        history[history["hour"].between(DAYTIME_HOUR_START, DAYTIME_HOUR_END)]
        .groupby(f"geohash{GEOHASH_PRECISION}")["demand"]
        .mean()
        .round(STATS_ROUNDING)
        .to_dict()
    )

    geo_std = (
        history.groupby(f"geohash{GEOHASH_PRECISION}")["demand"]
        .std()
        .fillna(0)
        .round(STATS_ROUNDING)
        .to_dict()
    )

    # Compute trend (slope) per geohash
    daily_geo = (
        history.groupby([f"geohash{GEOHASH_PRECISION}", "day"])["demand"]
        .mean()
        .reset_index()
    )

    geo_trend = (
        daily_geo.groupby(f"geohash{GEOHASH_PRECISION}")
        .apply(calculate_trend)
        .round(TREND_ROUNDING)
        .to_dict()
    )

    # =========================================================================
    # DAY-OF-WEEK STATISTICS
    # =========================================================================
    print("  - Day-of-week statistics...")
    
    dow_mean = {
        int(k): float(v)
        for k, v in (
            history.groupby("dow")["demand"]
            .mean()
            .round(STATS_ROUNDING)
            .to_dict()
            .items()
        )
    }

    geo_dow_mean = {
        f"{geo}_{dow}": float(value)
        for (geo, dow), value in (
            history.groupby([f"geohash{GEOHASH_PRECISION}", "dow"])["demand"]
            .mean()
            .round(STATS_ROUNDING)
            .items()
        )
    }

    # =========================================================================
    # TIME-SLOT STATISTICS
    # =========================================================================
    print("  - Time-slot statistics...")
    
    slot_mean = {
        int(k): float(v)
        for k, v in (
            history.groupby("time_slot")["demand"]
            .mean()
            .round(STATS_ROUNDING)
            .to_dict()
            .items()
        )
    }

    geo_slot_mean = {
        f"{geo}_{slot}": float(value)
        for (geo, slot), value in (
            history.groupby([f"geohash{GEOHASH_PRECISION}", "time_slot"])["demand"]
            .mean()
            .round(STATS_ROUNDING)
            .items()
        )
    }

    geo_slot_std = {
        f"{geo}_{slot}": float(value)
        for (geo, slot), value in (
            history.groupby([f"geohash{GEOHASH_PRECISION}", "time_slot"])["demand"]
            .std()
            .fillna(0)
            .round(STATS_ROUNDING)
            .items()
        )
    }

    dow_slot_mean = {
        f"{dow}_{slot}": float(value)
        for (dow, slot), value in (
            history.groupby(["dow", "time_slot"])["demand"]
            .mean()
            .round(STATS_ROUNDING)
            .items()
        )
    }

    # =========================================================================
    # THREE-WAY INTERACTIONS (GEOHASH + DOW + TIME_SLOT)
    # =========================================================================
    print("  - Three-way interactions (geohash + dow + time_slot)...")
    
    geo_dow_slot_mean = {
        f"{geo}_{dow}_{slot}": float(value)
        for (geo, dow, slot), value in (
            history.groupby(
                [f"geohash{GEOHASH_PRECISION}", "dow", "time_slot"]
            )["demand"]
            .mean()
            .round(STATS_ROUNDING)
            .items()
        )
    }

    # =========================================================================
    # GLOBAL FALLBACK VALUES
    # =========================================================================
    print("  - Computing global fallback values...")
    
    globals_lookup = {
        "geo_mean": float(np.mean(list(geo_mean.values()))),
        "geo_mean_daytime": float(np.mean(list(geo_mean_daytime.values()))),
        "slot_mean": float(np.mean(list(slot_mean.values()))),
        "geo_std": float(np.mean(list(geo_std.values()))),
        "dow_mean": float(np.mean(list(dow_mean.values()))),
        "geo_dow_mean": float(np.mean(list(geo_dow_mean.values()))),
        "geo_slot_mean": float(np.mean(list(geo_slot_mean.values()))),
        "dow_slot_mean": float(np.mean(list(dow_slot_mean.values()))),
        "geo_dow_slot_mean": float(np.mean(list(geo_dow_slot_mean.values()))),
        "geo_slot_std": float(np.mean(list(geo_slot_std.values()))),
        "geo_trend": 0.0,
    }

    return {
        "geo_mean": geo_mean,
        "geo_mean_daytime": geo_mean_daytime,
        "geo_std": geo_std,
        "geo_trend": geo_trend,
        "dow_mean": dow_mean,
        "geo_dow_mean": geo_dow_mean,
        "slot_mean": slot_mean,
        "geo_slot_mean": geo_slot_mean,
        "geo_slot_std": geo_slot_std,
        "dow_slot_mean": dow_slot_mean,
        "geo_dow_slot_mean": geo_dow_slot_mean,
        "globals": globals_lookup,
    }


def save_statistics(stats: Dict[str, Any], output_path: str = "lookup_tables.json") -> None:
    """
    Save computed statistics to JSON file.
    
    Args:
        stats: Dictionary of statistics from build_statistics()
        output_path: Path where to save the JSON file
    """
    with open(output_path, "w") as f:
        json.dump(stats, f, separators=(",", ":"))
    
    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"✓ Saved statistics to {output_path} ({size_mb:.1f} MB)")


def main() -> None:
    """Main entry point for feature engineering pipeline."""
    print(f"Loading historical data from {TRAINING_DATA_PATH}...")
    data = pd.read_csv(TRAINING_DATA_PATH)
    
    # Add time-based features
    data = add_time_features(data)
    
    # Filter to historical period and add day-of-week
    history = data[data["day"] <= HISTORY_CUTOFF_DAY].copy()
    history["dow"] = (history["day"] - 1) % 7
    
    print(f"Using {len(history):,} historical records")
    print(f"Date range: Days 1-{HISTORY_CUTOFF_DAY}")
    print()
    
    # Build all statistics
    statistics = build_statistics(history)
    
    # Save to file
    print()
    save_statistics(statistics)
    
    # Print summary
    print()
    print("=" * 70)
    print("FEATURE ENGINEERING SUMMARY")
    print("=" * 70)
    print(f"Unique geohashes:           {len(statistics['geo_mean']):,}")
    print(f"Time slots:                 {len(statistics['slot_mean']):,}")
    print(f"Day-of-week entries:        {len(statistics['dow_mean']):,}")
    print(f"Geohash-DOW combinations:   {len(statistics['geo_dow_mean']):,}")
    print(f"Geohash-Slot combinations:  {len(statistics['geo_slot_mean']):,}")
    print(f"DOW-Slot combinations:      {len(statistics['dow_slot_mean']):,}")
    print(f"3-way interactions:         {len(statistics['geo_dow_slot_mean']):,}")
    print("=" * 70)


if __name__ == "__main__":
    main()
