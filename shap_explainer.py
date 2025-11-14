import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt
import seaborn as sns
from clinical_groups import CLINICAL_GROUPS


def compute_and_plot_shap(model, X_test, feature_cols, top_n=8, n_samples=200,
                          output_path="shap_top_features.png"):

    print(f"Sampling {n_samples} rows for SHAP...")
    X_sample = X_test.sample(n_samples, random_state=42).copy()

    numeric_features = [
        f for f in feature_cols
        if pd.api.types.is_numeric_dtype(X_sample[f])
    ]
    X_sample = X_sample[numeric_features]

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



def shap_importance_by_group(model, X_test, n_samples=300,
                             output_path="shap_groups.png"):

    print(f"\nSampling {n_samples} rows for grouped SHAP...")
    X_sample = X_test.sample(n_samples, random_state=42).copy()

    num_cols = X_sample.select_dtypes(include=[np.number, "bool"]).columns
    X_sample = X_sample[num_cols].astype(float)

    print(f"Using {len(num_cols)} numeric features for SHAP grouping.")

    explainer = shap.TreeExplainer(model, model_output="raw")
    shap_vals = explainer.shap_values(
        X_sample,
        approximate=True,
        check_additivity=False
    )[1]

    shap_df = pd.DataFrame({
        "feature": X_sample.columns,
        "importance": np.abs(shap_vals).mean(axis=0)
    })

    grouped_importance = {}

    for group_name, feature_list in CLINICAL_GROUPS.items():
        overlap = shap_df[shap_df.feature.isin(feature_list)]
        if not overlap.empty:
            grouped_importance[group_name] = overlap["importance"].sum()

    group_df = (
        pd.DataFrame.from_dict(grouped_importance, orient="index",
                               columns=["importance"])
        .sort_values("importance")
    )

    plt.figure(figsize=(8, 6))
    group_df.plot(kind="barh", legend=False)
    plt.title("SHAP Importance by Clinical Group")
    plt.xlabel("Total SHAP importance (|mean SHAP|)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Saved grouped SHAP → {output_path}")

    return group_df


def shap_heatmap_compare(model_real, model_synth, X_test, top_n=20,
                         output_path="shap_heatmap_compare.png"):

    print("\nComputing SHAP values for REAL model...")
    X_sample = X_test.sample(300, random_state=42).copy()
    numeric_cols = X_sample.select_dtypes(include=[np.number, "bool"]).columns
    X_sample = X_sample[numeric_cols].astype(float)

    explainer_real = shap.TreeExplainer(model_real, model_output="raw")
    shap_real = explainer_real.shap_values(
        X_sample, approximate=True, check_additivity=False
    )[1]

    shap_real_mean = np.abs(shap_real).mean(axis=0)

    print("Computing SHAP values for SYNTHETIC model...")
    explainer_synth = shap.TreeExplainer(model_synth, model_output="raw")
    shap_synth = explainer_synth.shap_values(
        X_sample, approximate=True, check_additivity=False
    )[1]

    shap_synth_mean = np.abs(shap_synth).mean(axis=0)

    df = pd.DataFrame({
        "feature": numeric_cols,
        "real": shap_real_mean,
        "synthetic": shap_synth_mean
    })

    df_top = df.sort_values("real", ascending=False).head(top_n)

    heatmap_df = df_top.set_index("feature")

    plt.figure(figsize=(10, 8))
    sns.heatmap(heatmap_df, annot=False, cmap="viridis")
    plt.title("SHAP Comparison Heatmap: Real vs Synthetic Model")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Saved SHAP comparison heatmap → {output_path}")

    return heatmap_df


def shap_beeswarm_for_group(model, X_test, clinical_groups, group_name,
                            n_samples=150, bg_size=30, output_path=None):

    import warnings
    warnings.filterwarnings("ignore", category=UserWarning)

    print(f"\n[FAST] Running SHAP beeswarm for clinical group: {group_name}")


    X_full = X_test.sample(n_samples, random_state=42).copy()

    X_full = X_full.select_dtypes(include=[np.number, "bool"]).astype(float)

    background = X_full.sample(bg_size, random_state=0)

    explainer = shap.KernelExplainer(
        model.predict_proba,
        background.to_numpy()
    )

    shap_vals = explainer.shap_values(
        X_full.to_numpy(),
        nsamples=80  
    )[1]  

    group_feats = [f for f in clinical_groups[group_name] if f in X_full.columns]

    if len(group_feats) == 0:
        raise ValueError(f"No features found for clinical group '{group_name}'.")

    idx = [list(X_full.columns).index(f) for f in group_feats]

    shap_vals_group = shap_vals[:, idx]
    X_group = X_full[group_feats]

    if output_path is None:
        output_path = f"shap_fast_{group_name}.png"

    plt.figure(figsize=(10, 6))
    shap.summary_plot(
        shap_vals_group,
        X_group,
        max_display=len(group_feats),
        show=False
    )

    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"[FAST] Saved SHAP beeswarm for '{group_name}' → {output_path}")

    return group_feats
