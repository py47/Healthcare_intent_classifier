import os
import json
import random
from zipfile import ZipFile

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_dataset_from_zip(zip_path: str,
                          csv_name: str = "healthcare_intents_120k.csv",
                          meta_name: str = "metadata.json"):
    with ZipFile(zip_path, "r") as z:
        df = pd.read_csv(z.open(csv_name))
        meta = json.load(z.open(meta_name))
    classes = meta["intents"]
    return df, classes


def balanced_sample(df: pd.DataFrame, per_intent: int, seed: int):
    return (
        df.groupby("intent", group_keys=False)
          .apply(lambda x: x.sample(n=min(per_intent, len(x)), random_state=seed))
          .sample(frac=1, random_state=seed)
          .reset_index(drop=True)
    )


def make_splits(df_small: pd.DataFrame, seed: int):
    train_df, temp_df = train_test_split(
        df_small, test_size=0.30, stratify=df_small["intent"], random_state=seed
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["intent"], random_state=seed
    )
    return train_df, val_df, test_df


def build_label_maps(classes):
    label2id = {label: idx for idx, label in enumerate(classes)}
    id2label = {idx: label for label, idx in label2id.items()}
    return label2id, id2label


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)
