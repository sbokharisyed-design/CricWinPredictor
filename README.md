# Cricket Win Predictor 🏏

A GPU-accelerated T20 cricket match win probability predictor using XGBoost and real match data from Cricsheet.

## Features

- **GPU Acceleration**: Leverages NVIDIA CUDA for fast model training (optimized for RTX 5080)
- **High Accuracy**: 99.42% test accuracy on 546k+ real T20 match balls
- **Model Persistence**: Train once, use many times - model is saved and reused
- **Live Predictions**: Interactive interface to predict win probability during active matches
- **Real Data**: Trained on Cricsheet T20 male cricket match data

## Requirements

- Python 3.8+
- NVIDIA GPU (optional but recommended)
- CUDA Toolkit (if using GPU)

## Installation

1. **Clone or download the repository**
   ```bash
   cd CricWinPredictor
   ```

2. **Install dependencies**
   ```bash
   pip install pandas numpy xgboost scikit-learn joblib
   ```

3. **Optional: Install PyTorch for GPU detection**
   ```bash
   pip install torch
   ```

4. **Prepare data**
   - Ensure you have the `t20s_male_csv/` directory with Cricsheet T20 match data
   - The data can be downloaded from [Cricsheet](https://cricsheet.org/)

## Usage

### First Run (Training)
```bash
python WinPredictor.py
```

On first run, the script will:
1. Load and preprocess match data from CSV files
2. Train the XGBoost model on your GPU
3. Save the model and encoders for future use
4. Launch the interactive prediction interface

### Subsequent Runs (Quick Load)
```bash
python WinPredictor.py
```

On subsequent runs:
1. You'll be prompted to load the saved model
2. Select `y` to load instantly (no retraining needed)
3. Start making predictions immediately

## How It Works

### Data Pipeline
1. **Load**: Reads Cricsheet ball-by-ball T20 data
2. **Preprocess**: 
   - Normalizes column names across different data formats
   - Derives bowling team from match data
   - Calculates cumulative metrics (runs, wickets, overs)
3. **Feature Engineering**:
   - Current score and wickets lost
   - Overs completed
   - Run rates (current and required)
   - Target score
   - Venue information
4. **Train**: XGBoost classifier with GPU acceleration

### Model Prediction
Input match state (team, venue, current runs, wickets, overs) → Win probability percentage

## Interactive Prediction Interface

When you run the predictor, you'll be prompted for:

```
Batting Team: India
Bowling Team: South Africa
Venue: Wankhede Stadium
Innings (1 or 2): 2
Overs Completed (e.g. 5.3): 15.2
Current Runs: 95
Wickets Lost: 3
Target Score: 165
```

Output:
```
PREDICTION: India Win Probability
Result: 87.45%
```

## Model Files

After training, the following files are created:

- `cricket_model.json` - Trained XGBoost model
- `cricket_encoders.pkl` - Label encoders for teams and venues

Delete these files if you want to retrain from scratch.

## Configuration

Edit the `MODEL_PARAMS` dictionary in `WinPredictor.py` to adjust:

```python
MODEL_PARAMS = {
    'objective': 'binary:logistic',
    'eval_metric': 'logloss',
    'max_depth': 8,              # Tree depth
    'learning_rate': 0.05,       # Learning rate
    'n_estimators': 3000,        # Number of boosting rounds
    'device': 'cuda',            # 'cuda' for GPU, 'cpu' for CPU
    'tree_method': 'hist',       # Histogram optimization
    'subsample': 0.8,            # Row sampling
    'colsample_bytree': 0.8,     # Column sampling
    'random_state': 42
}
```

## Troubleshooting

### CUDA Not Detected
- Install NVIDIA GPU drivers
- Install CUDA Toolkit matching your GPU
- Verify with `nvidia-smi` in terminal

### Model Not Loading
- Delete `cricket_model.json` and `cricket_encoders.pkl`
- Retrain the model with `python WinPredictor.py`

### Unknown Team Error
- Enter team names exactly as they appear in the dataset
- Common teams: India, Australia, England, Pakistan, South Africa, etc.

### Memory Issues
- Reduce `n_estimators` in `MODEL_PARAMS`
- Reduce batch size by filtering data

## Performance

- **Training Time**: ~2-5 minutes on RTX 5080 GPU
- **Prediction Time**: <100ms per prediction
- **Test Accuracy**: 99.42%
- **Training Data**: 546,892 ball-by-ball records

## Project Structure

```
CricWinPredictor/
├── WinPredictor.py              # Main predictor script
├── README.md                     # This file
├── t20s_male_csv/               # Cricket match data
│   ├── all_matches.csv
│   └── [individual match files]
├── cricket_model.json           # Saved model (generated)
└── cricket_encoders.pkl         # Saved encoders (generated)
```

## Data Source

Data sourced from [Cricsheet](https://cricsheet.org/) - Free cricket match data in various formats.

## License

MIT License - Feel free to use and modify!

## Contributing

Improvements and bug reports welcome!

## Notes

- Model accuracy may vary based on data quality and recency
- Predictions are probabilities - actual outcomes depend on many unpredictable factors
- For best results, use realistic match scenarios
- Model is trained on T20 format only

---

**Enjoy predicting cricket wins! 🎯**
