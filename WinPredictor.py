import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import joblib
import warnings
import os
import glob

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------
# Folder name containing the Cricsheet data
DATA_PATH = 't20s_male_csv' 

# Model save paths
MODEL_PATH = 'cricket_model.json'
ENCODERS_PATH = 'cricket_encoders.pkl'

# Model Parameters optimized for NVIDIA 5080
MODEL_PARAMS = {
    'objective': 'binary:logistic',
    'eval_metric': 'logloss',
    'max_depth': 8,              # Deeper trees for complex game situations
    'learning_rate': 0.05,
    'n_estimators': 3000,        # High estimator count, let GPU chew through it
    'device': 'cuda',            # CRITICAL: Enables NVIDIA GPU acceleration
    'tree_method': 'hist',       # Optimized histogram algorithm for GPU
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'random_state': 42
}

# ---------------------------------------------------------
# 1. DATA LOADING & PREPROCESSING
# ---------------------------------------------------------
def load_and_process_data(path_input):
    print(f"Checking data source: {path_input}")
    
    df = None
    
    # 1. Handle Directory Input
    if os.path.isdir(path_input):
        # Optimization: Check if 'all_matches.csv' exists inside the folder first
        combined_file = os.path.join(path_input, 'all_matches.csv')
        
        if os.path.exists(combined_file):
            print(f"Found 'all_matches.csv' in {path_input}. Loading directly...")
            try:
                df = pd.read_csv(combined_file, low_memory=False)
            except Exception as e:
                print(f"Error reading combined file: {e}")
                return None
        else:
            # Fallback: Load all individual CSVs in the folder
            print(f"No 'all_matches.csv' found. Scanning for individual match files in {path_input}...")
            all_files = glob.glob(os.path.join(path_input, "*.csv"))
            
            if not all_files:
                print("!! No CSV files found in the folder.")
                return generate_dummy_data()
                
            print(f"Found {len(all_files)} files. Merging... (This may take a minute)")
            
            # Use a list comprehension for faster loading
            try:
                # Read only first file to check columns, then read all
                # This helps avoid memory spikes if columns mismatch, though Cricsheet is usually consistent
                df_list = [pd.read_csv(f, low_memory=False) for f in all_files]
                df = pd.concat(df_list, ignore_index=True)
            except Exception as e:
                print(f"Error merging files: {e}")
                return None

    # 2. Handle Single File Input
    elif os.path.exists(path_input):
        try:
            df = pd.read_csv(path_input, low_memory=False)
        except Exception as e:
            print(f"Error reading file: {e}")
            return None
            
    # 3. Handle Missing Data
    else:
        print(f"!! WARNING: Path '{path_input}' not found. Generating DUMMY data for demonstration.")
        return generate_dummy_data()

    print("Preprocessing ball-by-ball data...")

    # ---------------------------------------------------------
    # COLUMN NAME NORMALIZATION
    # ---------------------------------------------------------
    # Handle different Cricsheet CSV versions with varying column names
    column_mappings = {
        'over': 'ball',
        'runs_batter': 'runs_off_bat',
        'runs_extras': 'extras',
        'dismissal_kind': 'wicket_type'
    }
    
    for old_col, new_col in column_mappings.items():
        if old_col in df.columns and new_col not in df.columns:
            df.rename(columns={old_col: new_col}, inplace=True)
            print(f"  Renamed column '{old_col}' -> '{new_col}'")

    # ---------------------------------------------------------
    # GENDER FILTERING
    # ---------------------------------------------------------
    # Explicitly filter for Male matches if the column exists
    if 'gender' in df.columns:
        print("Filtering for 'male' matches only...")
        # Normalize case just to be safe (Male, male, MALE)
        df = df[df['gender'].str.lower() == 'male']
        
    if df.empty:
        print("!! Error: DataFrame is empty after filtering. Check your data source.")
        return None

    # Filter for relevant columns
    req_cols = ['match_id', 'innings', 'ball', 'batting_team', 
                'runs_off_bat', 'extras', 'wicket_type', 'venue', 'winner']
    
    # Keep only available columns
    available_cols = [c for c in req_cols if c in df.columns]
    df = df[available_cols].copy()

    # Filter to first 2 innings only
    df = df[df['innings'] <= 2]

    # Calculate Total Runs for each ball
    if 'runs_off_bat' in df.columns and 'extras' in df.columns:
        df['total_runs'] = df['runs_off_bat'] + df['extras']
    elif 'total_runs' in df.columns:
        print("  Using existing 'total_runs' column.")
    else:
        print("Warning: Standard run columns missing, attempting to use 'total_runs' if available or skipping.")
        return None

    # Identify Wickets (wicket_type is not null/NaN implies a wicket)
    df['is_wicket'] = df['wicket_type'].notna().astype(int)

    # ---------------------------------------------------------
    # DERIVE BOWLING TEAM
    # ---------------------------------------------------------
    # In each match, there are 2 teams. The bowling team is the team NOT batting.
    # We find both teams per match by looking at who bats in innings 1 and 2.
    print("Deriving bowling team from match data...")
    
    # Get unique batting teams per match
    teams_per_match = df.groupby('match_id')['batting_team'].unique().reset_index()
    teams_per_match.columns = ['match_id', 'teams']
    
    # Create a mapping dictionary
    match_teams_dict = {}
    for _, row in teams_per_match.iterrows():
        teams = list(row['teams'])
        if len(teams) >= 2:
            match_teams_dict[row['match_id']] = teams
    
    # Function to get bowling team
    def get_bowling_team(row):
        match_id = row['match_id']
        batting_team = row['batting_team']
        if match_id in match_teams_dict:
            teams = match_teams_dict[match_id]
            for team in teams:
                if team != batting_team:
                    return team
        return 'Unknown'
    
    df['bowling_team'] = df.apply(get_bowling_team, axis=1)
    
    # Remove matches where we couldn't determine bowling team
    df = df[df['bowling_team'] != 'Unknown']

    # ---------------------------------------------------------
    # AGGREGATION LOGIC
    # ---------------------------------------------------------
    # We need to turn ball-by-ball into cumulative match states.
    
    # Sort is crucial for cumulative sum
    df = df.sort_values(['match_id', 'innings', 'ball'])

    # Cumulative runs and wickets per innings
    df['current_score'] = df.groupby(['match_id', 'innings'])['total_runs'].cumsum()
    df['current_wickets'] = df.groupby(['match_id', 'innings'])['is_wicket'].cumsum()

    # Calculate Overs from ball number (e.g. 0.1, 0.2 ... 19.6)
    # Cricsheet 'ball' is often 0.1, 0.2. We convert to float for ML or keep as is.
    # Let's convert to raw ball count (0 to 120) for easier math
    def convert_ball_to_number(b):
        try:
            over = int(b)
            ball = int(round((b - over) * 10))
            return over * 6 + ball
        except:
            return 0

    df['balls_bowled'] = df['ball'].apply(convert_ball_to_number)
    df['overs_completed'] = df['balls_bowled'] / 6.0

    # ---------------------------------------------------------
    # CALCULATING TARGETS & RESULTS
    # ---------------------------------------------------------
    
    # Get Final Scores per innings
    total_scores = df.groupby(['match_id', 'innings'])['total_runs'].sum().reset_index()
    total_scores.rename(columns={'total_runs': 'final_score'}, inplace=True)

    # Merge final scores back
    df = df.merge(total_scores, on=['match_id', 'innings'])

    # Determine Winner
    match_agg = df.groupby(['match_id', 'innings']).last().reset_index()
    
    # Pivot to get Innings 1 score alongside Innings 2 rows
    scores_pivot = match_agg.pivot(index='match_id', columns='innings', values='final_score')
    
    # Handle cases where match might strictly only have 1 inning (abandoned)
    if 1 not in scores_pivot.columns or 2 not in scores_pivot.columns:
        print("Dropping incomplete matches (missing innings)...")
        scores_pivot = scores_pivot.dropna(subset=[1, 2])
    
    scores_pivot.columns = ['score_inn1', 'score_inn2']
    
    # Determine match winner info
    scores_pivot['inn1_won'] = scores_pivot['score_inn1'] > scores_pivot['score_inn2']
    
    # Join target and winner info back to main frame
    df = df.merge(scores_pivot, on='match_id')

    # Feature: Target
    # For Innings 1: Target is 0 (or unknown). 
    # For Innings 2: Target is score_inn1 + 1
    df['target_score'] = np.where(df['innings'] == 2, df['score_inn1'] + 1, 0)
    
    # Target Variable: Did the CURRENT batting team win?
    # If innings 1: Did Inn1 Win?
    # If innings 2: Did Inn2 Win? (which is !Inn1 Win)
    df['won_match'] = np.where(df['innings'] == 1, df['inn1_won'], ~df['inn1_won']).astype(int)

    # Calculate Run Rate and Required Run Rate
    df['crr'] = df['current_score'] / (df['overs_completed'] + 0.01) # Avoid div by zero
    
    # RRR only applies to innings 2
    df['runs_needed'] = df['target_score'] - df['current_score']
    df['balls_remaining'] = 120 - df['balls_bowled']
    df['rrr'] = np.where(df['innings'] == 2, df['runs_needed'] / (df['balls_remaining']/6.0 + 0.01), 0)

    # Clean up negatives or infinites
    df.replace([np.inf, -np.inf], 0, inplace=True)
    
    # Final cleanup of rows where balls > 120 (super overs or errors)
    df = df[df['balls_bowled'] <= 125]

    return df

def generate_dummy_data():
    """ Creates a synthetic dataset if user has no CSV """
    print("Generating 10,000 synthetic match balls...")
    data = []
    teams = ['India', 'Australia', 'England', 'Pakistan', 'South Africa', 'New Zealand', 'West Indies', 'Sri Lanka']
    venues = ['MCG', 'Lords', 'Wankhede', 'Eden Gardens']
    
    for _ in range(100): # 100 matches
        bat_team = np.random.choice(teams)
        bowl_team = np.random.choice([t for t in teams if t != bat_team])
        venue = np.random.choice(venues)
        target = np.random.randint(140, 220)
        
        # Innings 2 Chase Simulation
        curr_score = 0
        wickets = 0
        for ball in range(1, 121):
            if curr_score > target or wickets >= 10: break
            
            outcome = np.random.choice([0, 1, 2, 4, 6, 'w'], p=[0.4, 0.3, 0.1, 0.1, 0.05, 0.05])
            if outcome == 'w':
                wickets += 1
            else:
                curr_score += outcome
            
            # Row structure
            row = {
                'batting_team': bat_team, 'bowling_team': bowl_team, 'venue': venue,
                'current_score': curr_score, 'current_wickets': wickets,
                'balls_bowled': ball, 'overs_completed': ball/6,
                'innings': 2, 'target_score': target,
                'won_match': 1 if curr_score > target else 0,
                'gender': 'male' # Dummy data gender
            }
            data.append(row)
            
    df = pd.DataFrame(data)
    df['crr'] = df['current_score'] / df['overs_completed']
    df['runs_needed'] = df['target_score'] - df['current_score']
    df['balls_remaining'] = 120 - df['balls_bowled']
    df['rrr'] = df['runs_needed'] / (df['balls_remaining']/6.0 + 0.01)
    df.fillna(0, inplace=True)
    return df

# ---------------------------------------------------------
# 2. MODEL TRAINING
# ---------------------------------------------------------
def train_model(df):
    print("\nPreparing data for GPU Training...")
    
    # Encoders
    le_team = LabelEncoder()
    le_venue = LabelEncoder()
    
    # Combine teams to fit encoder on all possible teams
    all_teams = pd.concat([df['batting_team'], df['bowling_team']]).unique()
    le_team.fit(all_teams)
    le_venue.fit(df['venue'].unique())
    
    # Transform
    df['batting_team_code'] = le_team.transform(df['batting_team'])
    df['bowling_team_code'] = le_team.transform(df['bowling_team'])
    df['venue_code'] = le_venue.transform(df['venue'])
    
    # Features
    features = ['batting_team_code', 'bowling_team_code', 'venue_code', 
                'current_score', 'current_wickets', 'overs_completed', 
                'target_score', 'innings', 'crr', 'rrr']
    
    X = df[features]
    y = df['won_match']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    print(f"Training XGBoost on {len(X_train)} rows using NVIDIA GPU (device='cuda')...")
    
    model = xgb.XGBClassifier(**MODEL_PARAMS)
    model.fit(X_train, y_train, verbose=True)
    
    acc = model.score(X_test, y_test)
    print(f"Model Training Complete. Test Accuracy: {acc*100:.2f}%")
    
    return model, le_team, le_venue

# ---------------------------------------------------------
# MODEL SAVE/LOAD
# ---------------------------------------------------------
def save_model(model, le_team, le_venue):
    """Save trained model and encoders to disk"""
    print(f"\nSaving model to '{MODEL_PATH}'...")
    model.save_model(MODEL_PATH)
    
    print(f"Saving encoders to '{ENCODERS_PATH}'...")
    joblib.dump({'le_team': le_team, 'le_venue': le_venue}, ENCODERS_PATH)
    
    print("Model saved successfully! You can now skip training next time.")

def load_model():
    """Load trained model and encoders from disk"""
    if not os.path.exists(MODEL_PATH) or not os.path.exists(ENCODERS_PATH):
        return None, None, None
    
    print(f"Loading saved model from '{MODEL_PATH}'...")
    model = xgb.XGBClassifier()
    model.load_model(MODEL_PATH)
    
    print(f"Loading encoders from '{ENCODERS_PATH}'...")
    encoders = joblib.load(ENCODERS_PATH)
    
    print("Model loaded successfully!")
    return model, encoders['le_team'], encoders['le_venue']

def model_exists():
    """Check if a saved model exists"""
    return os.path.exists(MODEL_PATH) and os.path.exists(ENCODERS_PATH)

# ---------------------------------------------------------
# 3. LIVE INTERFACE
# ---------------------------------------------------------
def predict_live(model, le_team, le_venue):
    print("\n" + "="*50)
    print(" LIVE T20 WIN PREDICTOR (GPU ACCELERATED)")
    print("="*50)
    
    while True:
        try:
            print("\n--- Enter Match Details ---")
            
            # Team Inputs
            batting_team = input("Batting Team: ").strip()
            bowling_team = input("Bowling Team: ").strip()
            venue = input("Venue: ").strip()
            
            # Validation
            if batting_team not in le_team.classes_ or bowling_team not in le_team.classes_:
                print(f"Error: Unknown team. Available: {le_team.classes_[:5]}...")
                continue
                
            # Match State Inputs
            innings = int(input("Innings (1 or 2): "))
            overs = float(input("Overs Completed (e.g. 5.3): "))
            runs = int(input("Current Runs: "))
            wickets = int(input("Wickets Lost: "))
            
            target = 0
            if innings == 2:
                target = int(input("Target Score: "))
            
            # Derived Metrics
            crr = runs / overs if overs > 0 else 0
            rrr = 0
            if innings == 2:
                balls_rem = 120 - (int(overs) * 6 + (overs % 1 * 10))
                runs_need = target - runs
                rrr = runs_need / (balls_rem/6) if balls_rem > 0 else 99
            
            # Prepare Input Vector
            # Features: ['batting_team_code', 'bowling_team_code', 'venue_code', 'current_score', 'current_wickets', 'overs_completed', 'target_score', 'innings', 'crr', 'rrr']
            
            input_data = pd.DataFrame([{
                'batting_team_code': le_team.transform([batting_team])[0],
                'bowling_team_code': le_team.transform([bowling_team])[0],
                'venue_code': le_venue.transform([venue])[0] if venue in le_venue.classes_ else 0, # Default to 0 if new venue
                'current_score': runs,
                'current_wickets': wickets,
                'overs_completed': overs,
                'target_score': target,
                'innings': innings,
                'crr': crr,
                'rrr': rrr
            }])
            
            # Predict
            prob = model.predict_proba(input_data)[0][1] # Probability of Class 1 (Win)
            
            print("\n" + "-"*30)
            print(f"PREDICTION: {batting_team} Win Probability")
            print(f"Result: {prob*100:.2f}%")
            print("-"*30)
            
            if input("Predict another? (y/n): ").lower() != 'y':
                break
                
        except Exception as e:
            print(f"Error: {e}")

# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------
if __name__ == "__main__":
    # Check for GPU
    try:
        import torch
        if torch.cuda.is_available():
            print(f"CUDA Detected: {torch.cuda.get_device_name(0)}")
        else:
            print("CUDA not detected via Torch, but attempting XGBoost GPU parameters anyway.")
    except ImportError:
        pass

    # Check if a saved model exists
    model = None
    if model_exists():
        choice = input("Saved model found. Load it? (y/n): ").strip().lower()
        if choice == 'y':
            model, le_team, le_venue = load_model()
            if model is not None:
                predict_live(model, le_team, le_venue)
            else:
                print("Failed to load model. Will retrain...")
    
    # Train new model if not loaded
    if model is None:
        df = load_and_process_data(DATA_PATH)
        if df is not None:
            model, le_team, le_venue = train_model(df)
            save_model(model, le_team, le_venue)
            predict_live(model, le_team, le_venue)