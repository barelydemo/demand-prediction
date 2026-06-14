"""
Demand Prediction Pipeline - Main Training Script

This module orchestrates the complete demand prediction workflow:
1. Load and prepare historical training data
2. Engineer features from raw data
3. Encode categorical variables
4. Build fold-specific aggregated statistics
5. Train LightGBM models with K-Fold cross-validation
6. Generate predictions and evaluation metrics
7. Export final submission

The pipeline produces:
- Out-of-fold (OOF) predictions for validation
- Per-fold R² scores and feature importance
- Final predictions on test set
- Submission CSV file
"""

from typing import Dict, Tuple, Any
import logging

import pandas as pd
import numpy as np
import pygeohash as pgh
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import KFold
import lightgbm as lgb
from sklearn.metrics import r2_score, mean_squared_error

from config import (
    TRAINING_DATA_PATH,
    TRAIN_DATA_PATH,
    TEST_DATA_PATH,
    SUBMISSION_OUTPUT_PATH,
    HISTORY_CUTOFF_DAY,
    SLOTS_PER_HOUR,
    MINUTES_PER_SLOT,
    GEOHASH_PRECISION,
    LANE_TO_ROAD_TYPE,
    CATEGORICAL_COLUMNS,
    N_SPLITS,
    CV_SHUFFLE,
    CV_RANDOM_STATE,
    LIGHTGBM_PARAMS,
    LIGHTGBM_NUM_BOOST_ROUNDS,
    LIGHTGBM_EARLY_STOPPING_ROUNDS,
    LIGHTGBM_LOG_EVAL_PERIOD,
    MORNING_PEAK_HOUR_START,
    MORNING_PEAK_HOUR_END,
    EVENING_PEAK_HOUR_START,
    EVENING_PEAK_HOUR_END,
    NIGHT_HOUR_START_1,
    NIGHT_HOUR_END_1,
    NIGHT_HOUR_START_2,
    NIGHT_HOUR_END_2,
    REFERENCE_OOF_R2,
)

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)


# ============================================================================
# HISTORICAL DATA PREPARATION
# ============================================================================

def load_and_prepare_history() -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Load historical training data and compute global statistics.
    
    Returns:
        Tuple containing:
        - Historical features DataFrame
        - Dictionary of global fallback values
    """
    logger.info(f"Loading historical data from {TRAINING_DATA_PATH}...")
    hist_raw = pd.read_csv(TRAINING_DATA_PATH)
    
    # Extract time features
    hist_raw["hour"] = hist_raw["timestamp"].str.split(":").str[0].astype(int)
    hist_raw["minute"] = hist_raw["timestamp"].str.split(":").str[1].astype(int)
    hist_raw["time_slot"] = hist_raw["hour"] * SLOTS_PER_HOUR + hist_raw["minute"] // MINUTES_PER_SLOT
    
    # Filter to historical period
    hist = hist_raw[hist_raw["day"] <= HISTORY_CUTOFF_DAY].copy()
    hist["dow"] = (hist["day"] - 1) % 7
    
    logger.info(f"  Historical records: {len(hist):,}")
    logger.info(f"  Unique geohashes: {hist[f'geohash{GEOHASH_PRECISION}'].nunique()}")
    
    # Build lookup tables
    logger.info("Building statistical lookup tables...")
    
    geo_mean = (
        hist.groupby(f"geohash{GEOHASH_PRECISION}")["demand"]
        .mean().rename("geo_mean_hist").reset_index()
        .rename(columns={f"geohash{GEOHASH_PRECISION}": "geohash"})
    )
    
    hist_daytime = hist[hist["hour"].between(2, 13)]
    geo_mean_daytime = (
        hist_daytime.groupby(f"geohash{GEOHASH_PRECISION}")["demand"]
        .mean().rename("geo_mean_hist_tw").reset_index()
        .rename(columns={f"geohash{GEOHASH_PRECISION}": "geohash"})
    )
    
    slot_mean = (
        hist.groupby("time_slot")["demand"]
        .mean().rename("slot_mean_hist").reset_index()
    )
    
    geo_std = (
        hist.groupby(f"geohash{GEOHASH_PRECISION}")["demand"]
        .std().fillna(0).rename("geo_std_hist").reset_index()
        .rename(columns={f"geohash{GEOHASH_PRECISION}": "geohash"})
    )
    
    dow_mean = (
        hist.groupby("dow")["demand"]
        .mean().rename("dow_mean_hist").reset_index()
    )
    
    geo_dow_mean = (
        hist.groupby([f"geohash{GEOHASH_PRECISION}", "dow"])["demand"]
        .mean().rename("geo_dow_mean").reset_index()
        .rename(columns={f"geohash{GEOHASH_PRECISION}": "geohash"})
    )
    
    geo_slot_mean = (
        hist.groupby([f"geohash{GEOHASH_PRECISION}", "time_slot"])["demand"]
        .mean().rename("geo_slot_mean_hist").reset_index()
        .rename(columns={f"geohash{GEOHASH_PRECISION}": "geohash"})
    )
    
    dow_slot_mean = (
        hist.groupby(["dow", "time_slot"])["demand"]
        .mean().rename("dow_slot_mean_hist").reset_index()
    )
    
    geo_dow_slot_mean = (
        hist.groupby([f"geohash{GEOHASH_PRECISION}", "dow", "time_slot"])["demand"]
        .mean().rename("geo_dow_slot_mean_hist").reset_index()
        .rename(columns={f"geohash{GEOHASH_PRECISION}": "geohash"})
    )
    
    geo_slot_std = (
        hist.groupby([f"geohash{GEOHASH_PRECISION}", "time_slot"])["demand"]
        .std().fillna(0).rename("geo_slot_std_hist").reset_index()
        .rename(columns={f"geohash{GEOHASH_PRECISION}": "geohash"})
    )
    
    # Global fallback values
    globals_dict = {
        "GLOBAL_HIST_MEAN": geo_mean["geo_mean_hist"].mean(),
        "GLOBAL_HIST_TW_MEAN": geo_mean_daytime["geo_mean_hist_tw"].mean(),
        "GLOBAL_SLOT_HIST": slot_mean["slot_mean_hist"].mean(),
        "GLOBAL_STD_HIST": geo_std["geo_std_hist"].mean(),
        "GLOBAL_DOW_MEAN": dow_mean["dow_mean_hist"].mean(),
        "GLOBAL_GEO_DOW": geo_dow_mean["geo_dow_mean"].mean(),
        "GLOBAL_GEO_SLOT_HIST": geo_slot_mean["geo_slot_mean_hist"].mean(),
        "GLOBAL_DOW_SLOT_HIST": dow_slot_mean["dow_slot_mean_hist"].mean(),
        "GLOBAL_GEO_DOW_SLOT_HIST": geo_dow_slot_mean["geo_dow_slot_mean_hist"].mean(),
        "GLOBAL_GEO_SLOT_STD": geo_slot_std["geo_slot_std_hist"].mean(),
        "GLOBAL_GEO_TREND": 0.0,
    }
    
    logger.info("  ✓ Statistical tables computed")
    
    return {
        "hist": hist,
        "geo_mean": geo_mean,
        "geo_mean_daytime": geo_mean_daytime,
        "slot_mean": slot_mean,
        "geo_std": geo_std,
        "dow_mean": dow_mean,
        "geo_dow_mean": geo_dow_mean,
        "geo_slot_mean": geo_slot_mean,
        "dow_slot_mean": dow_slot_mean,
        "geo_dow_slot_mean": geo_dow_slot_mean,
        "geo_slot_std": geo_slot_std,
    }, globals_dict


def clean_missing_values(
    df: pd.DataFrame,
    weather_medians: pd.Series = None,
    road_mode: str = None,
    fit: bool = False,
) -> Tuple[pd.DataFrame, pd.Series, str]:
    """
    Handle missing values in Weather, Temperature, and RoadType.
    
    Args:
        df: DataFrame to clean
        weather_medians: Pre-computed weather-based temperature medians
        road_mode: Pre-computed mode for RoadType
        fit: If True, compute medians and mode; if False, apply pre-computed values
        
    Returns:
        Tuple of (cleaned_df, weather_medians, road_mode)
    """
    df = df.copy()
    
    if fit:
        # Compute from training data
        df.dropna(subset=["Weather"], inplace=True)
        weather_medians = df.groupby("Weather")["Temperature"].median()
        
        df["Temperature"] = df.apply(
            lambda r: weather_medians[r["Weather"]] if pd.isna(r["Temperature"]) else r["Temperature"],
            axis=1,
        )
        
        road_mode = df["RoadType"].mode()[0]
        df["RoadType"] = df.apply(
            lambda r: LANE_TO_ROAD_TYPE.get(r["NumberofLanes"], road_mode)
            if pd.isna(r["RoadType"])
            else r["RoadType"],
            axis=1,
        )
    else:
        # Apply pre-computed values
        df["Weather"] = df["Weather"].fillna(weather_medians.index[0])
        df["Temperature"] = df.apply(
            lambda r: weather_medians.get(r["Weather"], weather_medians.median())
            if pd.isna(r["Temperature"])
            else r["Temperature"],
            axis=1,
        )
        df["RoadType"] = df.apply(
            lambda r: LANE_TO_ROAD_TYPE.get(r["NumberofLanes"], road_mode)
            if pd.isna(r["RoadType"])
            else r["RoadType"],
            axis=1,
        )
    
    return df, weather_medians, road_mode


# ============================================================================
# FEATURE ENGINEERING
# ============================================================================

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create engineered features from raw data.
    
    Features created:
    - lat, lon: Geohash decoded coordinates
    - hour, minute, time_slot: Time decomposition
    - is_peak_morning, is_peak_evening, is_night: Time-based indicators
    - LargeVehicles, Landmarks: Binary encodings
    - dow: Day of week
    
    Args:
        df: DataFrame with raw features
        
    Returns:
        DataFrame with engineered features
    """
    df = df.copy()
    
    # Geohash features
    df["lat"] = df["geohash"].apply(lambda x: pgh.decode(x)[0])
    df["lon"] = df["geohash"].apply(lambda x: pgh.decode(x)[1])
    
    # Time features
    df["hour"] = df["timestamp"].str.split(":").str[0].astype(int)
    df["minute"] = df["timestamp"].str.split(":").str[1].astype(int)
    df["time_slot"] = df["hour"] * SLOTS_PER_HOUR + df["minute"] // MINUTES_PER_SLOT
    
    # Binary features
    df["LargeVehicles"] = (df["LargeVehicles"] == "Allowed").astype(int)
    df["Landmarks"] = (df["Landmarks"] == "Yes").astype(int)
    
    # Time-based indicators
    df["is_peak_morning"] = df["hour"].between(
        MORNING_PEAK_HOUR_START, MORNING_PEAK_HOUR_END
    ).astype(int)
    df["is_peak_evening"] = df["hour"].between(
        EVENING_PEAK_HOUR_START, EVENING_PEAK_HOUR_END
    ).astype(int)
    df["is_night"] = (
        df["hour"].between(NIGHT_HOUR_START_1, NIGHT_HOUR_END_1)
        | df["hour"].between(NIGHT_HOUR_START_2, NIGHT_HOUR_END_2)
    ).astype(int)
    
    # Day of week
    df["dow"] = (df["day"] - 1) % 7
    
    # Cleanup
    df.drop(columns=["minute", "timestamp"], inplace=True)
    
    return df


def attach_historical_features(
    df: pd.DataFrame,
    hist_stats: Dict[str, pd.DataFrame],
    globals_dict: Dict[str, float],
) -> pd.DataFrame:
    """
    Merge historical statistics into feature set.
    
    Args:
        df: DataFrame to enrich
        hist_stats: Dictionary of pre-computed historical statistics
        globals_dict: Dictionary of global fallback values
        
    Returns:
        DataFrame with historical features attached
    """
    df = df.copy()
    
    # Merge statistics
    merge_ops = [
        ("geo_mean", "geohash", "left"),
        ("geo_mean_daytime", "geohash", "left"),
        ("slot_mean", "time_slot", "left"),
        ("geo_std", "geohash", "left"),
        ("dow_mean", "dow", "left"),
        ("geo_dow_mean", ["geohash", "dow"], "left"),
        ("geo_slot_mean", ["geohash", "time_slot"], "left"),
        ("dow_slot_mean", ["dow", "time_slot"], "left"),
        ("geo_dow_slot_mean", ["geohash", "dow", "time_slot"], "left"),
        ("geo_slot_std", ["geohash", "time_slot"], "left"),
    ]
    
    for stat_name, on_cols, how in merge_ops:
        df = df.merge(hist_stats[stat_name], on=on_cols, how=how)
    
    # Fill missing values with global fallbacks
    df["geo_mean_hist"] = df["geo_mean_hist"].fillna(globals_dict["GLOBAL_HIST_MEAN"])
    df["geo_mean_hist_tw"] = df["geo_mean_hist_tw"].fillna(globals_dict["GLOBAL_HIST_TW_MEAN"])
    df["slot_mean_hist"] = df["slot_mean_hist"].fillna(globals_dict["GLOBAL_SLOT_HIST"])
    df["geo_std_hist"] = df["geo_std_hist"].fillna(globals_dict["GLOBAL_STD_HIST"])
    df["dow_mean_hist"] = df["dow_mean_hist"].fillna(globals_dict["GLOBAL_DOW_MEAN"])
    df["geo_dow_mean"] = df["geo_dow_mean"].fillna(globals_dict["GLOBAL_GEO_DOW"])
    df["geo_slot_mean_hist"] = df["geo_slot_mean_hist"].fillna(globals_dict["GLOBAL_GEO_SLOT_HIST"])
    df["dow_slot_mean_hist"] = df["dow_slot_mean_hist"].fillna(globals_dict["GLOBAL_DOW_SLOT_HIST"])
    
    # Handle sparse 3-way interactions
    mask = df["geo_dow_slot_mean_hist"].isna()
    df["geo_dow_slot_mean_hist"] = (
        df["geo_dow_slot_mean_hist"]
        .fillna(df["geo_slot_mean_hist"])
        .fillna(globals_dict["GLOBAL_GEO_DOW_SLOT_HIST"])
    )
    
    df["geo_slot_std_hist"] = df["geo_slot_std_hist"].fillna(globals_dict["GLOBAL_GEO_SLOT_STD"])
    
    logger.info(f"  Sparse 3-way fallback: {mask.sum():,} / {len(df):,} ({mask.mean()*100:.1f}%)")
    
    return df


# ============================================================================
# CATEGORICAL ENCODING & NEIGHBOR FEATURES
# ============================================================================

def encode_categorical(
    train_df: pd.DataFrame, test_df: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, LabelEncoder]]:
    """
    Encode categorical variables using LabelEncoder.
    
    Args:
        train_df: Training DataFrame
        test_df: Test DataFrame
        
    Returns:
        Tuple of (encoded_train, encoded_test, encoders_dict)
    """
    train_df = train_df.copy()
    test_df = test_df.copy()
    encoders = {}
    
    for col in CATEGORICAL_COLUMNS:
        le = LabelEncoder()
        combined = pd.concat([train_df[col], test_df[col]], axis=0).astype(str)
        le.fit(combined)
        
        train_df[col] = le.transform(train_df[col].astype(str))
        test_df[col] = le.transform(test_df[col].astype(str))
        encoders[col] = le
    
    return train_df, test_df, encoders


def get_8_neighbors(geohash: str) -> list:
    """
    Get 8 adjacent geohash neighbors (4 cardinal + 4 diagonal).
    
    Args:
        geohash: Geohash string
        
    Returns:
        List of 8 neighbor geohashes, or empty list if error
    """
    try:
        top = pgh.get_adjacent(geohash, "top")
        bottom = pgh.get_adjacent(geohash, "bottom")
        right = pgh.get_adjacent(geohash, "right")
        left = pgh.get_adjacent(geohash, "left")
        
        return [
            top, bottom, right, left,
            pgh.get_adjacent(top, "right"),
            pgh.get_adjacent(top, "left"),
            pgh.get_adjacent(bottom, "right"),
            pgh.get_adjacent(bottom, "left"),
        ]
    except Exception:
        return []


def add_neighbor_features(
    df: pd.DataFrame,
    neighbor_map: Dict[str, list],
    geo_mean_dict: Dict[str, float],
    global_mean: float,
) -> pd.DataFrame:
    """
    Add neighbor-based geohash mean as feature.
    
    Args:
        df: DataFrame to enrich
        neighbor_map: Pre-computed neighbor mappings
        geo_mean_dict: Geohash to mean demand mapping
        global_mean: Global fallback mean value
        
    Returns:
        DataFrame with neighbor feature added
    """
    df = df.copy()
    
    def compute_neighbor_mean(gh):
        neighbors = neighbor_map.get(gh, [])
        values = [geo_mean_dict.get(n, global_mean) for n in neighbors]
        return np.mean(values) if values else global_mean
    
    df["neighbor_geo_mean_hist"] = df["geohash"].map(compute_neighbor_mean)
    return df


# ============================================================================
# CROSS-VALIDATION & MODEL TRAINING
# ============================================================================

def build_fold_statistics(
    train_geohash: pd.Series,
    train_slot: pd.Series,
    train_day: pd.Series,
    train_demand: pd.Series,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, float]]:
    """
    Build fold-specific aggregated statistics using training data.
    
    Computes leave-one-out (LOO) geohash means and per-fold statistics.
    
    Args:
        train_geohash: Geohash values
        train_slot: Time slot values
        train_day: Day values
        train_demand: Target demand values
        
    Returns:
        Tuple of (geo_fold_df, geo_stats, slot_stats, day_stats, globals_dict)
    """
    # Geohash statistics
    geo_frame = pd.DataFrame({"geohash": train_geohash, "demand": train_demand})
    
    # Compute sum and count for LOO calculation
    geo_sum = geo_frame.groupby("geohash")["demand"].sum()
    geo_count = geo_frame.groupby("geohash")["demand"].count()
    
    geo_frame["geo_sum"] = geo_frame["geohash"].map(geo_sum)
    geo_frame["geo_count"] = geo_frame["geohash"].map(geo_count)
    
    global_mean = train_demand.mean()
    geo_frame["geo_mean_loo"] = np.where(
        geo_frame["geo_count"] > 1,
        (geo_frame["geo_sum"] - geo_frame["demand"]) / (geo_frame["geo_count"] - 1),
        global_mean,
    )
    
    # Geohash stats lookup
    geo_agg = (
        geo_frame.groupby("geohash")["demand"]
        .agg(geo_mean_fold="mean", geo_std="std", geo_count="count")
        .reset_index()
    )
    geo_agg["geo_std"] = geo_agg["geo_std"].fillna(0)
    
    # Time slot statistics
    slot_frame = pd.concat([train_slot.reset_index(drop=True), train_demand.reset_index(drop=True)], axis=1)
    slot_frame.columns = ["time_slot", "demand"]
    slot_stats = slot_frame.groupby("time_slot")["demand"].agg(slot_mean="mean").reset_index()
    
    # Day statistics
    day_frame = pd.concat([train_day.reset_index(drop=True), train_demand.reset_index(drop=True)], axis=1)
    day_frame.columns = ["day", "demand"]
    day_stats = day_frame.groupby("day")["demand"].agg(day_mean="mean", day_std="std").reset_index()
    day_stats["day_std"] = day_stats["day_std"].fillna(0)
    
    # Global statistics
    globals_fold = {
        "geo_mean": global_mean,
        "slot_mean": slot_stats["slot_mean"].mean(),
        "day_mean": day_stats["day_mean"].mean(),
        "day_std": day_stats["day_std"].mean(),
    }
    
    geo_stats_lookup = geo_agg[["geohash", "geo_mean_fold", "geo_std"]].rename(
        columns={"geo_mean_fold": "geo_mean"}
    )
    
    return geo_frame, geo_stats_lookup, slot_stats, day_stats, globals_fold


def attach_fold_features_train(
    df: pd.DataFrame,
    geo_frame: pd.DataFrame,
    geo_stats: pd.DataFrame,
    slot_stats: pd.DataFrame,
    day_stats: pd.DataFrame,
    globals_fold: Dict[str, float],
    neighbor_map: Dict[str, list],
) -> pd.DataFrame:
    """
    Attach fold-specific features for training set.
    
    Args:
        df: Training DataFrame
        geo_frame: Pre-computed geohash frame with LOO means
        geo_stats: Geohash-level statistics
        slot_stats: Time-slot statistics
        day_stats: Day-level statistics
        globals_fold: Global statistics for this fold
        neighbor_map: Neighbor mapping
        
    Returns:
        DataFrame with fold features attached
    """
    df = df.copy().reset_index(drop=True)
    
    # Add neighbor feature
    geo_mean_dict = dict(zip(geo_stats["geohash"], geo_stats["geo_mean"]))
    df["neighbor_geo_mean"] = df["geohash"].map(
        lambda gh: np.mean(
            [geo_mean_dict.get(n, globals_fold["geo_mean"]) for n in neighbor_map.get(gh, [])]
        )
        if neighbor_map.get(gh, [])
        else globals_fold["geo_mean"]
    )
    
    # Add LOO geo mean
    df["geo_mean"] = geo_frame["geo_mean_loo"].values
    
    # Merge statistics
    df = df.merge(geo_stats[["geohash", "geo_std"]], on="geohash", how="left")
    df = df.merge(slot_stats, on="time_slot", how="left")
    df = df.merge(day_stats, on="day", how="left")
    
    # Fill missing values
    for col, fallback in [
        ("geo_mean", globals_fold["geo_mean"]),
        ("geo_std", 0),
        ("slot_mean", globals_fold["slot_mean"]),
        ("day_mean", globals_fold["day_mean"]),
        ("day_std", globals_fold["day_std"]),
    ]:
        df[col] = df[col].fillna(fallback)
    
    df.drop(columns=["geohash"], inplace=True)
    return df


def attach_fold_features_val_test(
    df: pd.DataFrame,
    geo_stats: pd.DataFrame,
    slot_stats: pd.DataFrame,
    day_stats: pd.DataFrame,
    globals_fold: Dict[str, float],
    neighbor_map: Dict[str, list],
) -> pd.DataFrame:
    """
    Attach fold-specific features for validation/test set.
    
    Args:
        df: Validation/test DataFrame
        geo_stats: Geohash-level statistics
        slot_stats: Time-slot statistics
        day_stats: Day-level statistics
        globals_fold: Global statistics for this fold
        neighbor_map: Neighbor mapping
        
    Returns:
        DataFrame with fold features attached
    """
    df = df.copy()
    
    # Add neighbor feature
    geo_mean_dict = dict(zip(geo_stats["geohash"], geo_stats["geo_mean"]))
    df["neighbor_geo_mean"] = df["geohash"].map(
        lambda gh: np.mean(
            [geo_mean_dict.get(n, globals_fold["geo_mean"]) for n in neighbor_map.get(gh, [])]
        )
        if neighbor_map.get(gh, [])
        else globals_fold["geo_mean"]
    )
    
    # Merge statistics
    df = df.merge(geo_stats, on="geohash", how="left")
    df = df.merge(slot_stats, on="time_slot", how="left")
    df = df.merge(day_stats, on="day", how="left")
    
    # Fill missing values
    for col, fallback in [
        ("geo_mean", globals_fold["geo_mean"]),
        ("geo_std", 0),
        ("slot_mean", globals_fold["slot_mean"]),
        ("day_mean", globals_fold["day_mean"]),
        ("day_std", globals_fold["day_std"]),
    ]:
        df[col] = df[col].fillna(fallback)
    
    df.drop(columns=["geohash"], inplace=True)
    return df


# ============================================================================
# MAIN PIPELINE
# ============================================================================

def main() -> None:
    """Execute the complete demand prediction pipeline."""
    
    # Step 1: Load historical data and prepare statistics
    logger.info("=" * 70)
    logger.info("DEMAND PREDICTION PIPELINE")
    logger.info("=" * 70)
    logger.info("")
    
    hist_stats, globals_dict = load_and_prepare_history()
    logger.info("")
    
    # Step 2: Load and clean training/test data
    logger.info(f"Loading prediction data from {TRAIN_DATA_PATH} and {TEST_DATA_PATH}...")
    train_raw = pd.read_csv(TRAIN_DATA_PATH)
    test_raw = pd.read_csv(TEST_DATA_PATH)
    
    y_full = train_raw["demand"].copy()
    train_raw.drop(columns=["demand"], inplace=True)
    
    logger.info(f"  Train: {train_raw.shape}, Test: {test_raw.shape}")
    logger.info(f"  Demand - mean: {y_full.mean():.4f}, std: {y_full.std():.4f}, skew: {y_full.skew():.2f}")
    logger.info("")
    
    # Clean missing values
    logger.info("Handling missing values...")
    train_raw, weather_medians, road_mode = clean_missing_values(train_raw, fit=True)
    y_full = y_full.loc[train_raw.index].reset_index(drop=True)
    train_raw = train_raw.reset_index(drop=True)
    test_raw, _, _ = clean_missing_values(test_raw, weather_medians=weather_medians, road_mode=road_mode, fit=False)
    logger.info(f"  Train after cleaning: {train_raw.shape}")
    logger.info("")
    
    # Step 3: Engineer features
    logger.info("Engineering features...")
    train_eng = engineer_features(train_raw)
    test_eng = engineer_features(test_raw)
    logger.info(f"  Features: {train_eng.shape[1]} columns")
    logger.info("")
    
    # Step 4: Attach historical features
    logger.info("Attaching historical statistics...")
    train_eng = attach_historical_features(train_eng, hist_stats, globals_dict)
    test_eng = attach_historical_features(test_eng, hist_stats, globals_dict)
    logger.info(f"  Train: {train_eng.shape[1]} columns")
    logger.info("")
    
    # Step 5: Encode categorical variables
    logger.info("Encoding categorical variables...")
    train_eng, test_eng, encoders = encode_categorical(train_eng, test_eng)
    logger.info(f"  Encoded {len(CATEGORICAL_COLUMNS)} categorical columns")
    logger.info("")
    
    # Step 6: Setup neighbor features
    logger.info("Pre-computing neighbor geohash mappings...")
    test_ids = test_eng["Index"].copy()
    train_eng.drop(columns=["Index"], inplace=True)
    test_eng.drop(columns=["Index"], inplace=True)
    
    all_geohashes = pd.concat([train_eng["geohash"], test_eng["geohash"]]).unique()
    neighbor_map = {gh: get_8_neighbors(gh) for gh in all_geohashes}
    logger.info(f"  {len(neighbor_map):,} geohashes mapped")
    
    geo_mean_hist_dict = dict(
        zip(hist_stats["geo_mean"]["geohash"], hist_stats["geo_mean"]["geo_mean_hist"])
    )
    
    train_eng = add_neighbor_features(
        train_eng, neighbor_map, geo_mean_hist_dict, globals_dict["GLOBAL_HIST_MEAN"]
    )
    test_eng = add_neighbor_features(
        test_eng, neighbor_map, geo_mean_hist_dict, globals_dict["GLOBAL_HIST_MEAN"]
    )
    logger.info(f"  Train: {train_eng.shape[1]} columns (with neighbors)")
    logger.info("")
    
    # Step 7: Cross-validation training
    logger.info("=" * 70)
    logger.info(f"TRAINING: {N_SPLITS}-FOLD CROSS-VALIDATION")
    logger.info("=" * 70)
    logger.info("")
    
    kf = KFold(n_splits=N_SPLITS, shuffle=CV_SHUFFLE, random_state=CV_RANDOM_STATE)
    oof_preds = np.zeros(len(train_eng))
    test_preds = np.zeros(len(test_eng))
    fold_scores = []
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(train_eng)):
        logger.info(f"Fold {fold + 1}/{N_SPLITS}")
        
        # Build fold statistics
        y_train_fold = y_full.iloc[train_idx]
        geo_frame, geo_stats, slot_stats, day_stats, globals_fold = build_fold_statistics(
            train_eng["geohash"].iloc[train_idx],
            train_eng["time_slot"].iloc[train_idx],
            train_eng["day"].iloc[train_idx],
            y_train_fold,
        )
        
        # Prepare fold data
        X_train = attach_fold_features_train(
            train_eng.iloc[train_idx].copy(),
            geo_frame, geo_stats, slot_stats, day_stats, globals_fold, neighbor_map
        )
        X_val = attach_fold_features_val_test(
            train_eng.iloc[val_idx].copy(),
            geo_stats, slot_stats, day_stats, globals_fold, neighbor_map
        )
        X_test = attach_fold_features_val_test(
            test_eng.copy(),
            geo_stats, slot_stats, day_stats, globals_fold, neighbor_map
        )
        
        y_train = y_full.iloc[train_idx]
        y_val = y_full.iloc[val_idx]
        
        # Train LightGBM
        ds_train = lgb.Dataset(X_train, label=y_train)
        ds_val = lgb.Dataset(X_val, label=y_val, reference=ds_train)
        
        callbacks = [
            lgb.early_stopping(LIGHTGBM_EARLY_STOPPING_ROUNDS, verbose=False),
            lgb.log_evaluation(LIGHTGBM_LOG_EVAL_PERIOD),
        ]
        
        model = lgb.train(
            LIGHTGBM_PARAMS,
            ds_train,
            num_boost_round=LIGHTGBM_NUM_BOOST_ROUNDS,
            valid_sets=[ds_train, ds_val],
            valid_names=["train", "val"],
            callbacks=callbacks,
        )
        
        # Predictions
        oof_preds[val_idx] = model.predict(X_val, num_iteration=model.best_iteration)
        fold_r2 = r2_score(y_val, oof_preds[val_idx])
        fold_scores.append(fold_r2)
        
        test_fold_preds = model.predict(X_test, num_iteration=model.best_iteration)
        test_preds += test_fold_preds / N_SPLITS
        
        logger.info(f"  Fold R²: {fold_r2:.6f}  |  LB estimate: {max(0, 100 * fold_r2):.4f}")
        
        # Feature importance (fold 0 only)
        if fold == 0:
            importance = pd.Series(
                model.feature_importance(importance_type="gain"),
                index=X_train.columns,
            ).sort_values(ascending=False)
            logger.info("")
            logger.info("  Top 20 features by gain:")
            for i, (feat, val) in enumerate(importance.head(20).items(), 1):
                logger.info(f"    {i:2d}. {feat:30s} {val:10.0f}")
            logger.info("")
        
        logger.info("")
    
    # Step 8: Evaluate and save
    logger.info("=" * 70)
    logger.info("FINAL RESULTS")
    logger.info("=" * 70)
    
    oof_r2 = r2_score(y_full, oof_preds)
    oof_rmse = np.sqrt(mean_squared_error(y_full, oof_preds))
    
    logger.info(f"OOF RMSE:           {oof_rmse:.6f}")
    logger.info(f"OOF R²:             {oof_r2:.6f}  (ref: {REFERENCE_OOF_R2:.6f})")
    logger.info(f"OOF R² delta:       {oof_r2 - REFERENCE_OOF_R2:+.6f}")
    logger.info(f"LB Score (est.):    {max(0, 100 * oof_r2):.4f}")
    logger.info(f"Per-fold R²:        {[round(s, 4) for s in fold_scores]}")
    logger.info("=" * 70)
    logger.info("")
    
    # Save submission
    test_preds = np.clip(test_preds, 0, None)
    submission = pd.DataFrame({"Index": test_ids.values, "demand": test_preds})
    submission.to_csv(SUBMISSION_OUTPUT_PATH, index=False)
    
    logger.info(f"✓ Saved {SUBMISSION_OUTPUT_PATH}")
    logger.info("")
    logger.info("Submission preview:")
    logger.info(submission.head(10).to_string())
    logger.info("")


if __name__ == "__main__":
    main()
