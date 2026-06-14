"""
Configuration and constants for demand prediction pipeline.

This module centralizes all magic numbers, hyperparameters, and configuration
values used throughout the demand prediction project.
"""

from typing import Dict, Any

# ============================================================================
# DATA PATHS
# ============================================================================

TRAINING_DATA_PATH = "training.csv"
TRAIN_DATA_PATH = "train.csv"
TEST_DATA_PATH = "test.csv"
SUBMISSION_OUTPUT_PATH = "submission_v24.csv"

# ============================================================================
# DATA PROCESSING CONSTANTS
# ============================================================================

# Historical data cutoff
HISTORY_CUTOFF_DAY = 47

# Time slot configuration
MINUTES_PER_SLOT = 15
SLOTS_PER_HOUR = 60 // MINUTES_PER_SLOT

# Geohash configuration
GEOHASH_PRECISION = 6

# Road type mapping for missing values
LANE_TO_ROAD_TYPE = {4: "Highway", 5: "Highway"}

# ============================================================================
# CATEGORICAL FEATURES
# ============================================================================

CATEGORICAL_COLUMNS = ["RoadType", "Weather"]

# ============================================================================
# CROSS-VALIDATION CONFIGURATION
# ============================================================================

N_SPLITS = 5
CV_SHUFFLE = True
CV_RANDOM_STATE = 42

# ============================================================================
# LIGHTGBM HYPERPARAMETERS
# ============================================================================

LIGHTGBM_PARAMS: Dict[str, Any] = {
    # Objective and metric
    "objective": "regression_l2",
    "metric": "rmse",
    
    # Verbosity and parallel jobs
    "verbosity": -1,
    "n_jobs": -1,
    "seed": 42,
    
    # Learning rate
    "learning_rate": 0.014449001675466647,
    
    # Tree structure
    "num_leaves": 456,
    "max_depth": 9,
    "min_child_samples": 5,
    
    # Sampling
    "feature_fraction": 0.40152610747204887,
    "bagging_fraction": 0.7075066178801578,
    "bagging_freq": 5,
    
    # Regularization
    "lambda_l1": 2.422539242596695e-05,
    "lambda_l2": 0.0002455258605380822,
}

# LightGBM training configuration
LIGHTGBM_NUM_BOOST_ROUNDS = 8000
LIGHTGBM_EARLY_STOPPING_ROUNDS = 100
LIGHTGBM_LOG_EVAL_PERIOD = 500

# ============================================================================
# TIME FEATURES EXTRACTION
# ============================================================================

# Hour ranges for peak detection
MORNING_PEAK_HOUR_START = 7
MORNING_PEAK_HOUR_END = 10
EVENING_PEAK_HOUR_START = 17
EVENING_PEAK_HOUR_END = 21

# Night hours (wrapping around midnight)
NIGHT_HOUR_START_1 = 22
NIGHT_HOUR_END_1 = 23
NIGHT_HOUR_START_2 = 0
NIGHT_HOUR_END_2 = 5

# Daytime statistics
DAYTIME_HOUR_START = 2
DAYTIME_HOUR_END = 13

# ============================================================================
# NEIGHBOR FEATURES CONFIGURATION
# ============================================================================

# Geohash neighbor directions
NEIGHBOR_DIRECTIONS = ["top", "bottom", "right", "left"]
CORNER_COMBINATIONS = [
    ("top", "right"),
    ("top", "left"),
    ("bottom", "right"),
    ("bottom", "left"),
]

# ============================================================================
# FEATURE ENGINEERING OUTPUT
# ============================================================================

# Reference benchmark for model comparison
REFERENCE_OOF_R2 = 0.959192

# Rounding precision for statistics
STATS_ROUNDING = 8
TREND_ROUNDING = 10
