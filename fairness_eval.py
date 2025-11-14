import pandas as pd
import numpy as np
from sklearn.metrics import recall_score, precision_score, f1_score


def subgroup_metrics(df, y_true, y_pred, group_col, bins=None, labels=None):

    results = []

    if bins is not None:
        df[group_col] = pd.cut(df[group_col], bins=bins, labels=labels)

    for group in df[group_col].unique():
        mask = df[group_col] == group
        if mask.sum() < 50:
            continue  

        gt = y_true[mask]
        pr = y_pred[mask]

        results.append({
            "group": str(group),
            "n": len(gt),
            "recall": recall_score(gt, pr, zero_division=0),
            "precision": precision_score(gt, pr, zero_division=0),
            "f1": f1_score(gt, pr, zero_division=0),
        })

    return pd.DataFrame(results)


def evaluate_fairness(df, y_true, y_proba, threshold=0.15):
    y_pred = (y_proba >= threshold).astype(int)

    print("\n==================== FAIRNESS ANALYSIS ====================")
    age_bins = [0, 40, 65, 80, 120]
    age_labels = ["<40", "40–65", "65–80", "80+"]
    print("\nAge Groups:")
    df_age = subgroup_metrics(df.copy(), y_true, y_pred,
                              "age_original", bins=age_bins, labels=age_labels)
    print(df_age)

    print("\n Sex:")
    df_sex = subgroup_metrics(df, y_true, y_pred, "gender")
    print(df_sex)

    print("\nFrailty (dx_frailty):")
    df_frail = subgroup_metrics(df, y_true, y_pred, "dx_frailty")
    print(df_frail)

    print("\nComorbidity burden:")
    dx_cols = [c for c in df.columns if c.startswith("dx_")]
    df["comorbidity_count"] = df[dx_cols].sum(axis=1)

    comorb_bins = [0, 2, 6, 20, 200]
    comorb_labels = ["0–2", "3–6", "7–20", "20+"]
    df_comorb = subgroup_metrics(df.copy(), y_true, y_pred,
                                 "comorbidity_count",
                                 bins=comorb_bins,
                                 labels=comorb_labels)
    print(df_comorb)

    print("\n Arrival by ambulance (is_ambulance):")
    df_amb = subgroup_metrics(df, y_true, y_pred, "is_ambulance")
    print(df_amb)

    print("\nc/clusters")

    return {
        "age": df_age,
        "sex": df_sex,
        "frailty": df_frail,
        "comorbidity": df_comorb,
        "ambulance": df_amb,
    }
