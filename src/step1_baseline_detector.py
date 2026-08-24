"""
Step 1: Baseline anomaly detector, reproduced against the paper's labeled dataset.

Goal: given the labeled CPU-User series (system-14), build a sliding-window
feature representation and score anomalies with Isolation Forest. Validate
against the paper's ground-truth is_anomaly column using AUC-ROC and AUC-PR.

This is intentionally simple -- the point of this step is to have a correct,
understood baseline before adding prediction / root-cause layers on top of it.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, average_precision_score
import matplotlib.pyplot as plt

DATA_PATH = "data/labeled-dataset/data/labelled/system-14_cpu-user_anomalies.csv"
WINDOW_SIZE = 30          # number of samples per window (30 samples * 30s = 15 min)
STEP = 1                  # slide by 1 sample (dense scoring)
RANDOM_STATE = 42


def load_series(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.sort_values("timestamp").reset_index(drop=True)
    return df


def windowed_features(values: np.ndarray, window_size: int) -> np.ndarray:
    """
    Turn a 1D series into a 2D feature matrix, one row per timestamp,
    each row summarizing the trailing window ending at that timestamp.
    Features: mean, std, min, max, slope (linear fit), last-value-zscore.

    The first (window_size - 1) points don't have a full window --
    we backfill them with the first available full window's features
    so we don't lose rows from the output (keeps indices aligned with labels).
    """
    n = len(values)
    feats = np.zeros((n, 5), dtype=float)

    for i in range(window_size - 1, n):
        window = values[i - window_size + 1 : i + 1]
        mean = window.mean()
        std = window.std() if window.std() > 1e-9 else 1e-9
        mn = window.min()
        mx = window.max()
        # slope: fit a line to the window, take its coefficient
        x = np.arange(window_size)
        slope = np.polyfit(x, window, 1)[0]
        feats[i] = [mean, std, mn, mx, slope]

    # backfill the initial partial-window rows with the first full-window row
    if n >= window_size:
        feats[: window_size - 1] = feats[window_size - 1]

    return feats


def main():
    print(f"Loading data from {DATA_PATH}")
    df = load_series(DATA_PATH)
    print(f"Loaded {len(df)} rows. Anomaly rate: {df['is_anomaly'].mean():.4f}")

    values = df["value"].values
    labels = df["is_anomaly"].values

    print(f"Building windowed features (window_size={WINDOW_SIZE})...")
    X = windowed_features(values, WINDOW_SIZE)

    print("Fitting Isolation Forest...")
    # contamination='auto' avoids us cheating by peeking at the true anomaly rate
    clf = IsolationForest(
        n_estimators=200,
        contamination="auto",
        random_state=RANDOM_STATE,
    )
    clf.fit(X)

    # decision_function: higher = more normal. Flip sign so higher = more anomalous,
    # then min-max normalize to [0, 1] to match the paper's score-based convention.
    raw_scores = -clf.decision_function(X)
    scores = (raw_scores - raw_scores.min()) / (raw_scores.max() - raw_scores.min())

    auc_roc = roc_auc_score(labels, scores)
    auc_pr = average_precision_score(labels, scores)

    print("\n--- Results (compare to Table 5 in the paper) ---")
    print(f"AUC-ROC: {auc_roc:.3f}")
    print(f"AUC-PR : {auc_pr:.3f}")
    print("(Paper's Isolation-Forest-family result, Subsequence IF: AUC-ROC=1.0, AUC-PR=0.996)")
    print("(Ours will be lower -- we're using plain IF on hand-rolled window features,")
    print(" not the subsequence-aware adaptation from the paper. That gap is expected")
    print(" and is a good thing to explain in a defense: subsequence-IF partitions on")
    print(" whole subsequences, plain IF partitions on our engineered summary features.)")

    # Save scored output for later steps (prediction, root-cause) to reuse
    out = df.copy()
    out["anomaly_score"] = scores
    out_path = "outputs/step1_scored_cpu_user.csv"
    out.to_csv(out_path, index=False)
    print(f"\nSaved scored series to {out_path}")

    # Plot: raw series + scores + ground truth anomaly regions
    fig, axes = plt.subplots(2, 1, figsize=(14, 6), sharex=True)
    axes[0].plot(df["timestamp"], df["value"], linewidth=0.6, color="steelblue")
    anomaly_mask = df["is_anomaly"] == 1
    axes[0].fill_between(
        df["timestamp"], 0, df["value"].max(),
        where=anomaly_mask, color="red", alpha=0.15, label="Ground-truth anomaly"
    )
    axes[0].set_ylabel("CPU-User value")
    axes[0].legend(loc="upper right")
    axes[0].set_title("System-14 CPU-User: raw series with ground-truth anomaly regions")

    axes[1].plot(df["timestamp"], scores, linewidth=0.8, color="darkgreen")
    axes[1].fill_between(
        df["timestamp"], 0, 1,
        where=anomaly_mask, color="red", alpha=0.15
    )
    axes[1].set_ylabel("Anomaly score")
    axes[1].set_xlabel("timestamp (seconds into collection)")
    axes[1].set_title("Isolation Forest anomaly score")

    plt.tight_layout()
    plot_path = "outputs/step1_plot.png"
    plt.savefig(plot_path, dpi=130)
    print(f"Saved plot to {plot_path}")


if __name__ == "__main__":
    main()