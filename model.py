# -*- coding: utf-8 -*-
"""
Created on Wed Apr 26 02:51:30 2023

@author: JeffBradley
"""

import nflreadpy as nfl
import pandas as pd
import numpy as np
import pyarrow as pa

def getPlayCategorization(row):
    try:
        if row['play_type'] == 'run':
            # location = 'inside' if row['run_location'] == 'middle' else 'outside'
            return row['play_type'] + "_" + row['run_location']
        else:
            if row['air_yards'] < 10:
                depth = 'short'
            elif row['air_yards'] < 15:
                depth = 'middle'
            else:
                depth = 'deep'
            return row['play_type'] + "_" + depth
    except(TypeError):
        return None


pbp_cols = ['posteam', 'posteam_type', 'side_of_field', 'yardline_100', 
            'quarter_seconds_remaining', 'half_seconds_remaining', 
            'game_seconds_remaining', 'game_half', 'drive', 'qtr', 'down', 
            'goal_to_go', 'ydstogo', 'play_type', 'pass_location', 
            'run_location', 'desc', 'air_yards', 'posteam_score', 'defteam_score',
            'pass_length', 'defteam', 'week', 'roof', 'surface', 'home_coach', 
            'away_coach', 'score_differential']

data = nfl.load_pbp(seasons=[2025]).to_pandas()
data = data[pbp_cols]
# data.to_csv('./nfl_2025_new.csv', index=False);
# data = pd.read_csv('./nfl_2025_new.csv')

o_data = data[(data['play_type'] == 'run') | (data['play_type'] == 'pass')].copy()
o_data['play'] = o_data.apply (lambda row: getPlayCategorization(row), axis=1)
o_data = o_data[o_data['play'].notnull()]


cols_to_one_hot_encode = ['posteam', 'game_half', 'defteam', 'home_coach', 'away_coach']

cols_to_drop = [ 'goal_to_go', 'side_of_field', 'posteam_type', # 'offense_formation', 'offense_personnel', 'defense_personnel',
                'play_type', 'run_location','desc', 'pass_location',# 'old_game_id',
                # 'nflverse_game_id', 'possession_team', 'offense_players', 'defense_players',
                # 'n_offense', 'n_defense', 'play_id', 'players_on_play', 
                # 'defenders_in_box', 'number_of_pass_rushers', 
                'surface', 'roof', 'pass_length', 'air_yards',
                #  'was_pressure', 'route', 'defense_man_zone_type', 'defense_coverage_type', 'ngs_air_yards', 'time_to_throw'
                ]


from sklearn import preprocessing

fit_data = o_data


fit_data = fit_data.drop(cols_to_drop, axis = 1)

enc = preprocessing.OneHotEncoder(handle_unknown='ignore', sparse_output=False)
ohe_result = enc.fit_transform(fit_data[cols_to_one_hot_encode])
ohe_df = pd.DataFrame(ohe_result, columns=enc.get_feature_names_out())
fit_data = pd.concat([fit_data, ohe_df], axis = 1)
fit_data = fit_data.drop(cols_to_one_hot_encode, axis = 1)
    


cols_to_scale = ['game_seconds_remaining', 'yardline_100', 'quarter_seconds_remaining', 'half_seconds_remaining', 
'score_differential', 'ydstogo', 'drive']

fit_data = fit_data.dropna()

from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
fit_data[cols_to_scale] = scaler.fit_transform(fit_data[cols_to_scale])

from sklearn.model_selection import train_test_split
X = fit_data.drop('play', axis = 1)
Y = fit_data['play']


from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, GradientBoostingClassifier

from sklearn.metrics import accuracy_score, confusion_matrix


X = fit_data.drop('play', axis = 1)
Y = fit_data['play']

from imblearn.over_sampling import SMOTE
sm = SMOTE(random_state=42)
X_smote, Y_smote = sm.fit_resample(X, Y)
X_train, X_test, y_train, y_test = train_test_split(X_smote, Y_smote, test_size=0.3, random_state=42, stratify=Y_smote)

# best_acc = -1;
# best_i = -1;
# for i in range(100, 300):

# Optimized ExtraTreesClassifier with best hyperparameters
clf = ExtraTreesClassifier(n_estimators=40, max_depth=50, min_samples_split=2, min_samples_leaf=1, 
                           random_state=42, n_jobs=-1, max_features='sqrt')
clf.fit(X_train, y_train)
y_pred = clf.predict(X_test)
acc = accuracy_score(y_test, y_pred)

unique_label = np.unique([y_test, y_pred])

from sklearn.metrics import classification_report
print(accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred, target_names=unique_label))


import seaborn as sns
import matplotlib.pyplot as plt
cm = pd.DataFrame(confusion_matrix(y_test, y_pred), 
    index=['true:{:}'.format(x) for x in unique_label], 
    columns=['pred:{:}'.format(x) for x in unique_label]
)
fig, ax = plt.subplots(figsize = (12, 7))
sns.heatmap(cm, cmap ='RdYlGn', linewidths = 0.30, annot = True, fmt='g')

expl = sorted(list(zip(clf.feature_names_in_, clf.feature_importances_)), key = lambda x: x[1])

import pickle
import gzip

# Save compressed pickles to reduce disk usage
with gzip.open("onehotencoder.pickle.gz", "wb") as f:
    pickle.dump(enc, f)

with gzip.open("scaler.pickle.gz", "wb") as f:
    pickle.dump(scaler, f)
    
with gzip.open("play_predict.pickle.gz", "wb") as f:
    pickle.dump(clf, f)