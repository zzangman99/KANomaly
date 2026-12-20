import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset


@dataclass
class Series:
    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray
    labels: np.ndarray

    def __post_init__(self):
        if len(self.test) != len(self.labels):
            raise ValueError("Test samples and labels have different lengths.")
        if not np.isin(self.labels, [0, 1]).all():
            raise ValueError("Expected binary labels.")
        for values in (self.train, self.validation, self.test):
            if values.ndim != 2 or values.shape[1] != self.train.shape[1]:
                raise ValueError("Inconsistent channel dimensions.")
            if not np.isfinite(values).all():
                raise ValueError("Non-finite features.")


class Windows(Dataset):
    def __init__(self, values, window, stride):
        self.values = torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32))
        self.window = window
        self.stride = stride
        if len(values) < window:
            raise ValueError(f"Need at least {window} samples per split, got {len(values)}.")

    def __len__(self):
        return (len(self.values) - self.window) // self.stride + 1

    def __getitem__(self, index):
        start = index * self.stride
        return self.values[start:start + self.window]


def load_dataset(path, dataset):
    path = Path(path)
    if dataset == "PSM":
        train = np.nan_to_num(pd.read_csv(path / "train.csv").values[:, 1:])
        test = np.nan_to_num(pd.read_csv(path / "test.csv").values[:, 1:])
        labels = pd.read_csv(path / "test_label.csv").values[:, 1:]
    elif dataset == "SWaT":
        train = pd.read_csv(path / "swat_train2.csv").values[:, :-1]
        frame = pd.read_csv(path / "swat2.csv").values
        test, labels = frame[:, :-1], frame[:, -1]
    else:
        train = np.load(path / f"{dataset}_train.npy")
        test = np.load(path / f"{dataset}_test.npy")
        labels = np.load(path / f"{dataset}_test_label.npy")

    scaler = StandardScaler().fit(train)
    train = scaler.transform(train).astype(np.float32)
    test = scaler.transform(test).astype(np.float32)
    split = int(0.8 * len(train))
    return Series(train[:split], train[split:], test, labels.reshape(-1))


def zscore(values):
    mean = values.mean(axis=0, keepdims=True)
    std = values.std(axis=0, keepdims=True)
    return ((values - mean) / np.where(std == 0, 1e-8, std)).astype(np.float32)


def load_tsb_series(path):
    path = Path(path)
    boundary = re.search(r"_tr_([0-9]+)_", path.name)
    if boundary is None:
        raise ValueError(f"Missing training boundary in {path.name}")
    frame = pd.read_csv(path).dropna()
    if frame.columns[-1] != "Label":
        raise ValueError(f"Expected Label in the last column of {path.name}.")
    values = frame.iloc[:, :-1].to_numpy(dtype=np.float32)
    end = int(boundary.group(1))
    if not 0 < end <= len(values):
        raise ValueError(f"Invalid training boundary in {path.name}.")
    split = int(0.8 * end)
    return Series(
        zscore(values[:split]),
        zscore(values[split:end]),
        zscore(values),
        frame["Label"].to_numpy(),
    )
