import joblib
import numpy as np
from data_loader import load_dataset
from preprocessing import preprocess_dataset

rf_synthetic = joblib.load("random_forest_synthetic.joblib")
rf_original = joblib.load("random_forest_original.joblib")

data = load_dataset("dataset.csv")
X_train, X_test, y_train, y_test, feature_cols = preprocess_dataset(data)

y_proba_synth = rf_synthetic.predict_proba(X_test[feature_cols])[:, 1]
y_proba_orig = rf_original.predict_proba(X_test[feature_cols])[:, 1]

np.save("cache_y_test.npy", y_test.to_numpy())
np.save("cache_proba_synth.npy", y_proba_synth)
np.save("cache_proba_orig.npy", y_proba_orig)

print("Predictions saved in cache ")
