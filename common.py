import os
import urllib.request
import numpy as np
import pandas as pd
import torch

CONTEXT = 512   # how many past hours the model sees
HORIZON = 96    # how many future hours it predicts
URL = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv"


def make_windows(x):
    # Slide a window over the series: past 512 steps -> next 96 steps
    n = len(x) - CONTEXT - HORIZON + 1
    inputs = np.stack([x[i: i + CONTEXT] for i in range(n)])
    targets = np.stack([x[i + CONTEXT: i + CONTEXT + HORIZON] for i in range(n)])
    return torch.from_numpy(inputs), torch.from_numpy(targets)


def load_data():
    # Download the dataset once
    if not os.path.exists("ETTh1.csv"):
        urllib.request.urlretrieve(URL, "ETTh1.csv")

    df = pd.read_csv("ETTh1.csv")
    data = df.drop(columns=["date"]).values.astype(np.float32)   # 7 columns

    # Split in time order: 8640 train, 2880 validation, 2880 test
    train = data[:8640]
    val = data[8640 - CONTEXT: 11520]
    test = data[11520 - CONTEXT: 14400]

    # Normalize using only training statistics
    mean, std = train.mean(axis=0), train.std(axis=0)
    train, val, test = [(x - mean) / std for x in (train, val, test)]

    return make_windows(train), make_windows(val), make_windows(test)


def mse_mae(pred, true):
    mse = ((pred - true) ** 2).mean().item()
    mae = (pred - true).abs().mean().item()
    return mse, mae