import numpy as np
import joblib
from fairness_eval import evaluate_fairness
from data_loader import load_dataset
from preprocessing import preprocess_dataset
from model_eval import evaluate_threshold
from shap_explainer import compute_and_plot_shap


print("Loading cached prediction")

y_test = np.load("cache_y_test.npy")
y_proba_synth = np.load("cache_proba_synth.npy")
y_proba_orig = np.load("cache_proba_orig.npy")

print("Predictions loaded from cache")


print("METRICS ")
evaluate_threshold("Synthetic", y_test, y_proba_synth, 0.15)
evaluate_threshold("Original", y_test, y_proba_orig, 0.15)


print("\nPreparing SHAP inputs...")

dataset = load_dataset("dataset.csv")
X_train, X_test, y_train, y_test_clean, feature_cols = preprocess_dataset(dataset)

rf_orig = joblib.load("random_forest_original.joblib")


'''compute_and_plot_shap(
    model=rf_orig,
    X_test=X_test,
    feature_cols=feature_cols,
    top_n=8,
    n_samples=200,
    output_path="shap_top_features.png"
)'''


fair_df = X_test.copy()
fair_df["gender"] = dataset.loc[X_test.index, "gender"]
fair_df["age_original"] = dataset.loc[X_test.index, "age_original"]
fair_df["is_ambulance"] = dataset.loc[X_test.index, "is_ambulance"]
fair_df["dx_frailty"] = dataset.loc[X_test.index, "dx_frailty"]

evaluate_fairness(fair_df, y_test, y_proba_orig, threshold=0.15)

print("Fairness analysis complete")