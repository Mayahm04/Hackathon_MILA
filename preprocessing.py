import re
import pandas as pd
from typing import List, Tuple
from sklearn.model_selection import train_test_split

def get_cols(df: pd.DataFrame) -> Tuple[List[str], List[str], List[str], str]:

    DX_COLS = [dx for dx in df.columns if re.compile("^(dx_).+").search(dx)]
    ADM_COLS = [adm for adm in df.columns if re.compile("^(adm_).+").search(adm)]

    CAT_COLS = ['gender', 'living_status', 'admission_group', 'service_group']
    CONT_COLS = ["age_original", "ed_visit_count", "ho_ambulance_count", "total_duration"]
    OTHER_BIN_COLS = ["flu_season", "is_ambulance", "is_icu_start_ho", "is_urg_readm", "has_dx"]

    OYM = "oym"
    BIN_COLS = DX_COLS + ADM_COLS + OTHER_BIN_COLS

    return CONT_COLS, BIN_COLS, CAT_COLS, OYM


def preprocess_dataset(data: pd.DataFrame):
    cont_cols, bin_cols, cat_cols, target = get_cols(data)

    data_ohe = pd.get_dummies(data, columns=cat_cols, dtype=int)
    ohe_cat_cols = [c for c in data_ohe.columns if c not in data.columns]

    feature_cols = cont_cols + bin_cols + ohe_cat_cols

    X_train, X_test, y_train, y_test = train_test_split(
        data_ohe, data[target], test_size=0.5, random_state=42
    )

    return X_train, X_test, y_train, y_test, feature_cols
