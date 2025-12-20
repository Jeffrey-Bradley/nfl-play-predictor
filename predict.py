# -*- coding: utf-8 -*-
"""
Prediction script for NFL play type prediction
Loads pickled encoder and model to make predictions on new plays
"""

import pickle
import gzip
import pandas as pd
import numpy as np
import sys
from sklearn.preprocessing import StandardScaler

# Load the pickled encoder, scaler, and model
with gzip.open("onehotencoder.pickle.gz", "rb") as f:
    enc = pickle.load(f)

with gzip.open("scaler.pickle.gz", "rb") as f:
    scaler = pickle.load(f)

with gzip.open("play_predict.pickle.gz", "rb") as f:
    clf = pickle.load(f)



def get_possible_coaches():
    """
    Extract the set of coach names present in the OneHotEncoder used by this project.

    Returns:
        List[str]: Sorted list of unique coach names found in encoder feature names
                   (combines both `home_coach` and `away_coach` categories).
    """
    try:
        feature_names = list(enc.get_feature_names_out())
    except Exception:
        # If encoder isn't available or doesn't implement the method, return empty list
        return []

    coaches = set()
    for fname in feature_names:
        if fname.startswith('home_coach_'):
            coaches.add(fname[len('home_coach_'):])
        elif fname.startswith('away_coach_'):
            coaches.add(fname[len('away_coach_'):])

    return sorted(coaches)

def predict_play(posteam, game_half, defteam, home_coach, away_coach, 
                 yardline_100, quarter_seconds_remaining, half_seconds_remaining, 
                 game_seconds_remaining, ydstogo, drive, down, posteam_score, defteam_score, week, qtr):
    """
    Predict the next play type given game state
    
    Parameters:
    - posteam: offensive team (e.g., 'WAS', 'KC')
    - game_half: 'Half1' or 'Half2'
    - defteam: defensive team (e.g., 'DAL', 'PHI')
    - home_coach: home team coach name
    - away_coach: away team coach name
    - yardline_100: yards to goal line (1-100)
    - quarter_seconds_remaining: seconds remaining in quarter
    - half_seconds_remaining: seconds remaining in half
    - game_seconds_remaining: seconds remaining in game
    - ydstogo: yards to go for first down
    - drive: drive number
    - down: current down (1-4)
    - posteam_score: offensive team's current score
    - defteam_score: defensive team's current score
    - week: week number
    - qtr: quarter number (1-4)
    
    Returns:
    - prediction: predicted play type (pass_deep, pass_middle, pass_short, run_left, run_middle, run_right)
    - probabilities: dict of class probabilities
    """
    
    # Create input dataframe with one row
    input_data = pd.DataFrame({
        'posteam': [posteam],
        'game_half': [game_half],
        'defteam': [defteam],
        'home_coach': [home_coach],
        'away_coach': [away_coach],
        'yardline_100': [yardline_100],
        'quarter_seconds_remaining': [quarter_seconds_remaining],
        'half_seconds_remaining': [half_seconds_remaining],
        'game_seconds_remaining': [game_seconds_remaining],
        'ydstogo': [ydstogo],
        'drive': [drive],
        'down': [down],
        'qtr': [qtr],
        'posteam_score': [posteam_score],
        'defteam_score': [defteam_score],
        'week': [week],
        'score_differential': [posteam_score - defteam_score]
    })
    
    # One-hot encode categorical features
    cols_to_encode = ['posteam', 'game_half', 'defteam', 'home_coach', 'away_coach']
    
    # Transform categorical features — encoder is configured with handle_unknown='ignore'
    ohe_result = enc.transform(input_data[cols_to_encode])
    
    ohe_df = pd.DataFrame(ohe_result, columns=enc.get_feature_names_out())
    
    # Drop original categorical columns and add encoded ones
    input_data = input_data.drop(cols_to_encode, axis=1)
    input_data = pd.concat([input_data, ohe_df], axis=1)
    
    # Scale numerical features using the saved scaler
    cols_to_scale = ['game_seconds_remaining', 'yardline_100', 'quarter_seconds_remaining', 
                     'half_seconds_remaining', 'score_differential', 'ydstogo', 'drive']
    
    input_data[cols_to_scale] = scaler.transform(input_data[cols_to_scale])
    
    # Reorder columns to match training data
    input_data = input_data[clf.feature_names_in_]
    
    # Make prediction
    prediction = clf.predict(input_data)[0]
    probabilities = clf.predict_proba(input_data)[0]

    print("clf size 2:", sys.getsizeof(clf))
    prob_dict = dict(zip(clf.classes_, probabilities))
    
    return prediction, prob_dict


if __name__ == "__main__":
    print("=" * 60)
    print("NFL Play Predictor - Example Predictions")
    print("=" * 60)
    
    # Example 1: Early game, neutral situation
    print("\n[Example 1] Early Game, Neutral Situation")
    print("  Washington at Arizona, Q1, 2nd & 7, at Arizona 35-yard line")
    prediction, probs = predict_play(
        posteam='WAS',
        game_half='Half1',
        defteam='ARI',
        home_coach='Ron Rivera',
        away_coach='Jonathan Gannon',
        yardline_100=35,
        quarter_seconds_remaining=900,
        half_seconds_remaining=1800,
        game_seconds_remaining=3600,
        ydstogo=7,
        drive=1,
        down=2,
        qtr=1,
        posteam_score=0,
        defteam_score=0,
        week=1
    )
    
    print(f"  Prediction: {prediction}")
    print("  Probabilities:")
    for play_type, prob in sorted(probs.items(), key=lambda x: x[1], reverse=True):
        print(f"    {play_type:15}: {prob:.4f} ({prob*100:.2f}%)")
    
    # Example 2: Goal line situation
    print("\n[Example 2] Goal Line Situation")
    print("  Kansas City at Buffalo, Q4, 1st & Goal, at Buffalo 5-yard line")
    prediction, probs = predict_play(
        posteam='KC',
        game_half='Half2',
        defteam='BUF',
        home_coach='Sean McDermott',
        away_coach='Andy Reid',
        yardline_100=5,
        quarter_seconds_remaining=300,
        half_seconds_remaining=300,
        game_seconds_remaining=300,
        ydstogo=5,
        drive=8,
        down=1,
        qtr=4,
        posteam_score=20,
        defteam_score=17,
        week=5
    )
    
    print(f"  Prediction: {prediction}")
    print("  Probabilities:")
    for play_type, prob in sorted(probs.items(), key=lambda x: x[1], reverse=True):
        print(f"    {play_type:15}: {prob:.4f} ({prob*100:.2f}%)")
    
    # Example 3: Long yardage situation  
    print("\n[Example 3] Long Yardage / Late Game")
    print("  Dallas at Philadelphia, Q4, 3rd & 10, at Philadelphia 40-yard line")
    prediction, probs = predict_play(
        posteam='DAL',
        game_half='Half2',
        defteam='PHI',
        home_coach='Jonathan Sirianni',
        away_coach='Mike McCarthy',
        yardline_100=40,
        quarter_seconds_remaining=120,
        half_seconds_remaining=120,
        game_seconds_remaining=120,
        ydstogo=10,
        drive=10,
        down=3,
        qtr=4,
        posteam_score=21,
        defteam_score=24,
        week=12
    )
    
    print(f"  Prediction: {prediction}")
    print("  Probabilities:")
    for play_type, prob in sorted(probs.items(), key=lambda x: x[1], reverse=True):
        print(f"    {play_type:15}: {prob:.4f} ({prob*100:.2f}%)")
