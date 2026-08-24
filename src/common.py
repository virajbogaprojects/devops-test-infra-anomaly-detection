"""
Shared functions for anomaly detection and lead-time prediction.
Used by the per-metric scripts (CPU-User, Sys-Thermal, ...) so we don't
duplicate the same windowing / blocking / labeling logic for every metric.
"""

import numpy as np
import pandas as pd


def windowed_features(values: np.ndarray, window_size: int) -> np.ndarray:
    """
    Turn a 1D series into a 2D feature matrix, one row per timestamp,
    summarizing the trailing window ending at that timestamp.
    Features: mean, std, min, max, slope (linear fit).
    """
    n = len(values)
    feats = np.zeros((n, 5), dtype=float)
    for i in range(window_size - 1, n):
        window = values[i - window_size + 1: i + 1]
        mean = window.mean()
        std = window.std() if window.std() > 1e-9 else 1e-9
        mn = window.min()
        mx = window.max()
        x = np.arange(window_size)
        slope = np.polyfit(x, window, 1)[0]
        feats[i] = [mean, std, mn, mx, slope]
    if n >= window_size:
        feats[: window_size - 1] = feats[window_size - 1]
    return feats


def find_anomaly_blocks(df: pd.DataFrame) -> list[dict]:
    """Identify contiguous runs of is_anomaly==1 as separate anomaly occurrences."""
    block_id = (df["is_anomaly"].diff() != 0).cumsum()
    blocks = []
    for bid, group in df[df["is_anomaly"] == 1].groupby(block_id):
        blocks.append({
            "block_id": bid,
            "onset_ts": group["timestamp"].min(),
            "end_ts": group["timestamp"].max(),
            "n_points": len(group),
        })
    return blocks


def build_lead_label(df: pd.DataFrame, blocks: list[dict], lead_seconds: int) -> np.ndarray:
    """1 for points in [onset - lead_seconds, onset), 0 elsewhere."""
    label = np.zeros(len(df), dtype=int)
    ts = df["timestamp"].values
    for b in blocks:
        onset = b["onset_ts"]
        lead_start = onset - lead_seconds
        mask = (ts >= lead_start) & (ts < onset)
        label[mask] = 1
    return label