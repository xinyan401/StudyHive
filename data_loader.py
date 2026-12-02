"""
Load the GLUE Quora Question Pairs (QQP) dataset from Parquet files.

Download (free): https://huggingface.co/datasets/nyu-mll/glue/tree/main/qqp
Place train-00000-of-00001.parquet and validation-00000-of-00001.parquet
in the data/ folder.
"""

import os
import shutil

import pandas as pd

import config


def _read_parquet(path):
    """Read with pandas (pyarrow/fastparquet); fall back to the built-in reader."""
    try:
        return pd.read_parquet(path, columns=["question1", "question2", "label"])
    except ImportError:
        print("  (pyarrow not installed - using the built-in Parquet reader, "
              "this takes about a minute)")
        from parquet_lite import read_columns
        cols = read_columns(path, ["question1", "question2", "label"])
        for c in ("question1", "question2"):
            cols[c] = [v.decode("utf-8", "replace") if isinstance(v, bytes) else v
                       for v in cols[c]]
        return pd.DataFrame(cols)


def _search_folders(path):
    here = os.path.dirname(os.path.abspath(__file__))
    home = os.path.expanduser("~")
    return [os.path.dirname(path), here, os.path.dirname(here),
            os.path.join(home, "Downloads"), os.path.join(home, "Desktop"),
            os.path.join(home, "Documents"), os.path.join(home, "PycharmProjects")]


def _find(path):
    """Find the dataset file. Looks in data/, the project folders, and the
    usual Downloads/Desktop/Documents/PycharmProjects folders (up to 4 levels
    deep), also accepting browser-renamed copies such as
    'train-00000-of-00001 (1).parquet'. A file found elsewhere is copied into
    data/ so later runs find it straight away."""
    if os.path.exists(path):
        return path
    stem = os.path.splitext(os.path.basename(path))[0]
    for folder in _search_folders(path):
        if not os.path.isdir(folder):
            continue
        base_depth = folder.rstrip(os.sep).count(os.sep)
        for root, dirs, files in os.walk(folder):
            if root.count(os.sep) - base_depth >= 4:
                dirs[:] = []
            dirs[:] = [d for d in dirs if not d.startswith(".")
                       and d not in ("__pycache__", "node_modules", "venv")]
            hits = sorted(f for f in files
                          if f.startswith(stem) and f.endswith(".parquet"))
            if hits:
                found = os.path.join(root, hits[0])
                print(f"  found {hits[0]} in {root}")
                try:
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    shutil.copyfile(found, path)
                    print(f"  copied it to {path}")
                    return path
                except OSError:
                    return found
    return path


def _listing(folder):
    try:
        return ", ".join(sorted(os.listdir(folder))) or "(empty)"
    except OSError:
        return "(folder does not exist)"


def _load(path):
    path = _find(path)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"\nDataset file not found: {path}\n"
            f"Files currently in the data folder: {_listing(os.path.dirname(path))}\n"
            "Download it from https://huggingface.co/datasets/nyu-mll/glue/tree/main/qqp "
            "and place it in the data/ folder.")
    df = _read_parquet(path)
    df = df[["question1", "question2", "label"]].dropna()
    df["question1"] = df["question1"].astype(str).str.strip()
    df["question2"] = df["question2"].astype(str).str.strip()
    df = df[(df["question1"] != "") & (df["question2"] != "")]
    df["label"] = df["label"].astype(int)
    return df.reset_index(drop=True)


def load_qqp():
    print("Loading QQP dataset...")
    train = _load(config.TRAIN_FILE)
    validation = _load(config.VALIDATION_FILE)
    print(f"  training pairs:   {len(train):,} "
          f"({train['label'].mean():.1%} duplicates)")
    print(f"  validation pairs: {len(validation):,} "
          f"({validation['label'].mean():.1%} duplicates)")
    return train, validation
