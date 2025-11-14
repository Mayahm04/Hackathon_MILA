import pandas as pd

def load_dataset(path="dataset.csv"):
    data = pd.read_csv(path)
    data = data.groupby("patient_id").apply(
        lambda x: x.sample(1, random_state=42),
        include_groups=False
    ).reset_index(drop=True)

    return data
