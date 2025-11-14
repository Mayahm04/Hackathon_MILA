# shap_explainer.py
import numpy as np
import shap
import matplotlib.pyplot as plt


def compute_and_plot_shap(model, X_test, feature_cols, top_n=8, n_samples=200,
                          output_path="shap_top_features.png"):

    print(f"Sampling {n_samples} rows for SHAP...")
    X_sample = X_test.sample(n_samples, random_state=42)

    importances = model.feature_importances_
    idx_top = np.argsort(importances)[::-1][:top_n]
    top_features = np.array(feature_cols)[idx_top]

    print("Top features used:", top_features)

    X_shap_small = X_sample[top_features].astype(float)

    print("Running SHAP TreeExplainer...")
    explainer = shap.TreeExplainer(model, model_output="raw")

    shap_values = explainer.shap_values(
        X_shap_small,
        approximate=True,
        check_additivity=False
    )

    print("Saving SHAP figure...")
    shap.summary_plot(
        shap_values[1],
        X_shap_small,
        max_display=top_n,
        show=False
    )

    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f"Saved SHAP figure as {output_path} ✓")

    return top_features
