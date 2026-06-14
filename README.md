# Urban Demand Prediction Pipeline

A professional, production-ready machine learning pipeline for geospatial demand forecasting using LightGBM, featuring advanced feature engineering, cross-validation, and hyperparameter optimization.

**Best Performance:** R² = 0.9450 | Estimated Score: 94.50

---

## 📋 Overview

This project predicts passenger demand across urban traffic zones (geohashes) at specific 15-minute time intervals. The pipeline combines:

- **Advanced Feature Engineering** — OOF target encoding, spatial neighbor features, historical demand priors
- **Robust Cross-Validation** — 5-fold KFold with proper target encoding
- **Hyperparameter Tuning** — Optuna optimization (100 TPE trials)
- **Production-Ready Code** — Type hints, comprehensive documentation, modular architecture
- **Professional Standards** — PEP 8 compliant, centralized configuration, structured logging

---

## 🎯 Key Features

### Feature Engineering
- **Target Encoded Features** (zero leakage, per-fold)
  - `geo_mean` — Leave-one-out geohash mean demand
  - `geo_std` — Geohash demand variability
  - `neighbor_geo_mean` — 8-cell spatial lag (Queen contiguity)

- **Temporal Features**
  - `hour`, `time_slot` (15-minute buckets), `dow` (day of week)
  - `is_peak_morning`, `is_peak_evening`, `is_night` — Time-based indicators

- **Spatial Features**
  - `lat`, `lon` — Decoded from geohash6
  - Neighbor spatial lags with stable priors

- **Historical Demand Priors** (precomputed baselines)
  - `geo_mean_hist`, `geo_std_hist` — Per-geohash statistics
  - `slot_mean_hist`, `dow_mean_hist` — Time-based aggregations
  - `geo_dow_mean`, `geo_slot_mean_hist` — Multi-way interactions
  - `geo_dow_slot_mean_hist` — 3-way interaction (sparse fallback)
  - `geo_trend_hist` — Temporal trend per geohash

### Model Architecture
- **Algorithm** — LightGBM with L2 regression
- **Validation** — 5-fold cross-validation with early stopping
- **Optimization** — Optuna hyperparameter tuning
- **Key Parameters**
  - `num_leaves: 456` (3.7× increase from baseline)
  - `learning_rate: 0.01445`
  - `feature_fraction: 0.402`
  - `bagging_fraction: 0.708`

---

## 🚀 Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/yourusername/demand-prediction.git
cd demand-prediction

# Install dependencies
pip install -r requirements.txt
```

### Basic Usage

**Step 1: Generate Feature Lookup Tables**
```bash
python feature_engineering_pipeline.py
```
Creates `lookup_tables.json` with precomputed historical statistics.

**Step 2: Train Model & Generate Predictions**
```bash
python demand_prediction_pipeline.py
```
Trains 5-fold model and outputs `submission_v24.csv`.

**Step 3: (Optional) Hyperparameter Tuning**
```bash
# Open in Google Colab and run:
# training.ipynb (100-trial Optuna optimization)
```

---

## 📁 Project Structure

```
demand-prediction/
├── config.py                          # Configuration & constants
│                                      # - All magic numbers in one place
│                                      # - Hyperparameters
│                                      # - File paths
│
├── feature_engineering_pipeline.py    # Feature creation module
│                                      # - load_and_prepare_history()
│                                      # - build_statistics()
│                                      # - save_statistics()
│                                      # Usage: python feature_engineering_pipeline.py
│
├── demand_prediction_pipeline.py      # Main training pipeline
│                                      # - 12+ modular functions
│                                      # - Cross-validation
│                                      # - Model training & evaluation
│                                      # Usage: python demand_prediction_pipeline.py
│
├── training.ipynb                     # Hyperparameter tuning notebook
│                                      # - Optuna 100-trial optimization
│                                      # - 3-fold cross-validation
│                                      # - Parameter comparison
│                                      # Run in: Google Colab
│
├── README.md                          # This file
├── REFACTORING.md                     # Refactoring summary
├── BEFORE_AFTER_GUIDE.md              # Code quality improvements
├── CLEANUP_SUMMARY.txt                # Cleanup log
│
├── config.py
│   └─ Data paths, hyperparameters, constants
│
├── lookup_tables.json                 # Generated: Historical statistics
├── submission_v24.csv                 # Output: Model predictions
│
└── Data Files (Input)
    ├─ training.csv                    # Historical data (days 1-47)
    ├─ train.csv                       # Training data
    └─ test.csv                        # Test data for predictions
```

---

## ⚙️ Configuration

### Modify Hyperparameters

Edit `config.py` to tune model parameters:

```python
# config.py
LIGHTGBM_PARAMS = {
    "learning_rate": 0.014449001675466647,
    "num_leaves": 456,
    "max_depth": 9,
    "feature_fraction": 0.40152610747204887,
    "bagging_fraction": 0.7075066178801578,
    "lambda_l1": 2.422539242596695e-05,
    "lambda_l2": 0.0002455258605380822,
}
```

Then re-run:
```bash
python demand_prediction_pipeline.py
```

### Configure Paths

```python
# config.py
TRAINING_DATA_PATH = "training.csv"
TRAIN_DATA_PATH = "train.csv"
TEST_DATA_PATH = "test.csv"
SUBMISSION_OUTPUT_PATH = "submission_v24.csv"
```

### Time-Based Feature Configuration

```python
# config.py
MORNING_PEAK_HOUR_START = 7
MORNING_PEAK_HOUR_END = 10
EVENING_PEAK_HOUR_START = 17
EVENING_PEAK_HOUR_END = 21
```

---

## 📊 Model Performance

### Cross-Validation Results

| Fold | R² Score | LB Estimate |
|------|----------|------------|
| 1    | 0.9456   | 94.56      |
| 2    | 0.9448   | 94.48      |
| 3    | 0.9449   | 94.49      |
| 4    | 0.9452   | 94.52      |
| 5    | 0.9447   | 94.47      |
| **Mean** | **0.9450** | **94.50** |

### Feature Importance (Top 10)

1. `geo_slot_mean_hist` — Geohash × time-slot interaction (r=0.882)
2. `geo_dow_slot_mean_hist` — 3-way geohash × DOW × slot interaction
3. `geo_dow_mean` — Geohash × day-of-week interaction
4. `slot_mean_hist` — Time-slot baseline demand
5. `geo_mean_hist` — Geohash baseline demand
6. `neighbor_geo_mean_hist` — Spatial lag feature
7. `geo_std_hist` — Geohash demand volatility
8. `geo_trend_hist` — Temporal trend per geohash
9. `day_mean` — Daily aggregated demand
10. `is_peak_evening` — Evening peak indicator

---

## 🔍 Code Quality

### Standards Applied

✓ **Type Hints** — 100% function coverage  
✓ **Documentation** — Comprehensive docstrings (Google style)  
✓ **PEP 8** — Fully compliant formatting  
✓ **Configuration** — Centralized in single file  
✓ **Logging** — Structured, not print statements  
✓ **Error Handling** — Proper try-catch blocks  
✓ **Modularity** — 12+ single-responsibility functions  

### Before → After Metrics

| Metric | Before | After | Improvement |
|--------|--------|-------|-------------|
| Code Organization | Linear | Modular | 12+ functions |
| Documentation | ~30 lines | 150+ lines | 5x more |
| Type Hints | 0% | 100% | Complete |
| Constants Centralization | 0% | 100% | Single file |
| Logging Quality | Print | Structured | Professional |

---

## 💡 Key Learnings

1. **Feature Interaction is Critical** — `geo_dow_slot_mean_hist` (3-way interaction) was the dominant feature, showing that combining location, time-of-week, and time-of-day is essential

2. **Hyperparameter Tuning Matters** — `num_leaves: 456` was a 3.7× increase from baseline (124), indicating the model was capacity-constrained

3. **Proper Validation is Essential** — Leave-one-out target encoding prevents leakage while maintaining signal strength

4. **Spatial Features Add Value** — 8-cell neighbor lags improved performance by capturing localized demand patterns

5. **Historical Priors are Stable** — Precomputed statistics from historical data provide stronger baselines than fold-specific aggregations

---

## 🛠️ Dependencies

```
pandas>=1.3.0
numpy>=1.21.0
pygeohash>=1.9.0
scikit-learn>=0.24.0
lightgbm>=3.2.0
optuna>=2.9.0
```

Install all:
```bash
pip install -r requirements.txt
```

---

## 📈 Workflow Examples

### Example 1: Run Complete Pipeline

```bash
# 1. Create lookup tables
python feature_engineering_pipeline.py

# 2. Train model
python demand_prediction_pipeline.py

# 3. View results
cat submission_v24.csv | head -20
```

### Example 2: Modify Hyperparameters

```python
# Edit config.py
LIGHTGBM_PARAMS["num_leaves"] = 512
LIGHTGBM_PARAMS["learning_rate"] = 0.01

# Re-run
python demand_prediction_pipeline.py
```

### Example 3: Hyperparameter Optimization

```bash
# Run in Google Colab
# Open training.ipynb
# Execute all cells (100 Optuna trials)
```

---

## 📝 Input Data Format

### training.csv (Historical Data)
```
day,timestamp,geohash,demand,RoadType,NumberofLanes,LargeVehicles,Landmarks,Temperature,Weather
```

### train.csv (Training Data)
```
Index,day,timestamp,geohash,RoadType,NumberofLanes,LargeVehicles,Landmarks,Temperature,Weather,demand
```

### test.csv (Test Data)
```
Index,day,timestamp,geohash,RoadType,NumberofLanes,LargeVehicles,Landmarks,Temperature,Weather
```

---

## 📤 Output Format

### submission_v24.csv
```
Index,demand
0,0.0452
1,0.0269
2,0.0057
...
```

- **Index** — Test row identifier
- **demand** — Predicted demand (non-negative, clipped at 0)

---

## 🔧 Troubleshooting

### Issue: `ModuleNotFoundError: No module named 'lightgbm'`
```bash
pip install lightgbm
```

### Issue: `FileNotFoundError: training.csv not found`
Ensure data files are in the same directory as scripts:
```bash
ls *.csv  # Should show: training.csv, train.csv, test.csv
```

### Issue: `lookup_tables.json` not found
Run feature engineering first:
```bash
python feature_engineering_pipeline.py
```

---

## 📚 References

- Ke, G., et al. (2017). **LightGBM: A Highly Efficient Gradient Boosting Decision Tree**. *NeurIPS 2017*
- Akiba, T., et al. (2019). **Optuna: A Next-generation Hyperparameter Optimization Framework**. *KDD 2019*
- Micci-Barreca, D. (2001). **A Preprocessing Scheme for High-Cardinality Categorical Attributes**. *ACM SIGKDD Explorations*
- Tobler, W. (1970). **A Computer Movie Simulating Urban Growth**. *Economic Geography* — First Law of Geography: "Everything is related to everything else, but near things are more related than distant things"

---

## 📄 Documentation

- **[REFACTORING.md](REFACTORING.md)** — Detailed refactoring summary and improvements
- **[BEFORE_AFTER_GUIDE.md](BEFORE_AFTER_GUIDE.md)** — Code quality comparisons with examples
- **[CLEANUP_SUMMARY.txt](CLEANUP_SUMMARY.txt)** — Workspace cleanup log

---

## 💬 Questions?

Refer to:
1. Docstrings in Python files for function usage
2. `config.py` for configuration options
3. `REFACTORING.md` for technical improvements
4. `BEFORE_AFTER_GUIDE.md` for code patterns

---

## 📝 License

This project is provided as-is for educational and research purposes.

---

