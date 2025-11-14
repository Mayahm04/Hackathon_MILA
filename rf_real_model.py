import json
import re
from typing import Tuple, List

import joblib
import pandas as pd
from scipy.stats import uniform
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split, RandomizedSearchCV
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import shap

# main.py
import numpy as np
import joblib

from data_loader import load_dataset
from preprocessing import preprocess_dataset
from model_eval import evaluate_threshold
from shap_explainer import generate_shap_plots
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

from data_loader import load_dataset
from preprocessing import preprocess_dataset
from model_eval import evaluate_threshold
from shap_explainer import selected_features_20


print("Loading cached predictions...")

y_test = np.load("cache_y_test.npy")
y_proba_synth = np.load("cache_proba_synth.npy")
y_proba_orig = np.load("cache_proba_orig.npy")
def get_cols(df: pd.DataFrame) -> Tuple[List[str], List[str], List[str], str]:
    """
    Returns predictors to use for the POYM task.

    Args:
        df (pd.DataFrame): Dataframe containing all variables

    Returns:
        List of predictors to use for the POYM task.
    """

    # Comorbidities diagnostic variables
    DX_COLS = [dx for dx in list(df.columns) if re.compile("^(dx_).+").search(dx)]

    # Admission diagnosis variables
    ADM_COLS = [adm for adm in list(df.columns) if re.compile("^(adm_).+").search(adm)]

    # Demographic, previous care utilization and characteristics of the current admission variables
    CAT_COLS = ['gender', 'living_status', 'admission_group', 'service_group']
    CONT_COLS = ["age_original", "ed_visit_count", "ho_ambulance_count", "total_duration"]
    OTHER_BIN_COLS = ["flu_season", "is_ambulance", "is_icu_start_ho", "is_urg_readm", "has_dx"]

    # Target variable
    OYM = "oym"

    # Binary columns
    BIN_COLS = DX_COLS + ADM_COLS + OTHER_BIN_COLS

    return CONT_COLS, BIN_COLS, CAT_COLS, OYM

# Install the data
# Windows =>
# import urllib.request
# url = "https://zenodo.org/records/12954673/files/dataset.csv"
# output_path = "dataset.csv"
# urllib.request.urlretrieve(url, output_path)

# Linux =>
# subprocess.run(" wget https://zenodo.org/records/12954673/files/dataset.csv", shell=True, check=True)


# Read the data
data = pd.read_csv('dataset.csv')
cont_cols, bin_cols, cat_cols, target = get_cols(data)

# Select one single visit per patient to avoid data leakage
data = data.groupby("patient_id").apply(lambda x: x.sample(1, random_state=42), include_groups=False).reset_index(drop=True)

# One hot encoding for categorical variables
onehot_data = pd.get_dummies(data, columns=cat_cols,  dtype=int)
onehot_cat_cols = [c for c in onehot_data.columns if c not in data.columns]

# Split to learning and holdout set
x_train, x_test, y_train, y_test = train_test_split(onehot_data, data[target], test_size=0.5, random_state=42)


# Define feature columns
feature_cols = cont_cols + bin_cols + onehot_cat_cols
import joblib
rf_synthetic = joblib.load("random_forest_synthetic.joblib")
rf_original = joblib.load("random_forest_original.joblib")

# Save the trained model
#joblib.dump(best_model, "random_forest_synthetic.joblib")
joblib.dump(rf_original,"testModelHakima")

from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
import numpy as np

def evaluate_model(model_name, y_true, y_proba, threshold):
    """
    Compute metrics for a given threshold.
    """
    y_pred = (y_proba >= threshold).astype(int)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    print(f"\n===== {model_name} — Threshold {threshold} =====")
    print(f"AUC: {roc_auc_score(y_true, y_proba):.4f}")
    print(f"Accuracy: {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall (Sensitivity): {rec:.4f}")
    print(f"F1-score: {f1:.4f}")
    print(f"Confusion matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print("============================================\n")





# ---- THRESHOLD SCENARIOS ----

# 1) Scenario 1:1 = stricter threshold ≈ 0.50
thr_1_to_1 = 0.50

evaluate_model("Synthetic Model", y_test, y_proba_synth, thr_1_to_1)
evaluate_model("Original Model", y_test, y_proba_orig, thr_1_to_1)

# 2) Scenario 1:10 = clinicians tolerate more false positives ≈ 0.15–0.20
thr_1_to_10 = 0.15

evaluate_model("Synthetic Model", y_test, y_proba_synth, thr_1_to_10)
evaluate_model("Original Model", y_test, y_proba_orig, thr_1_to_10)




def plot_feature_importance(model, feature_cols, title):
    importances = model.feature_importances_
    idx = np.argsort(importances)[::-1]  # sorted descending

    plt.figure(figsize=(8, 10))
    plt.title(title)
    plt.barh(np.array(feature_cols)[idx][:20], importances[idx][:20])
    plt.gca().invert_yaxis()
    plt.xlabel("Feature Importance")
    plt.tight_layout()
    plt.show()

# Synthetic model
plot_feature_importance(rf_synthetic, feature_cols, "Top 20 Feature Importances — Synthetic Model")

# Original model
plot_feature_importance(rf_original, feature_cols, "Top 20 Feature Importances — Original Model")

# ---- ULTRA FAST + ULTRA CLEAR SHAP ----
TOP_N = 8         # nombre de features à afficher
N_SAMPLES = 200   # nombre de lignes

# 1. Sample rows
X_sample = x_test[feature_cols].sample(N_SAMPLES, random_state=42)

# 2. Select TOP_N most important features
importances = rf_original.feature_importances_
idx_top = np.argsort(importances)[::-1][:TOP_N]
top_features = np.array(feature_cols)[idx_top]

X_shap_small = X_sample[top_features]

# 3. SHAP computation — fast mode
explainer = shap.TreeExplainer(rf_original, model_output="raw")
shap_values = explainer.shap_values(
    X_shap_small,
    approximate=True,
    check_additivity=False
)

# 4. Plot and save
shap.summary_plot(
    shap_values[1],
    X_shap_small,
    max_display=TOP_N,
    show=False
)

plt.savefig("shap_top_features.png", dpi=300, bbox_inches='tight')
plt.close()

print("Saved SHAP as shap_top_features.png ✓")
