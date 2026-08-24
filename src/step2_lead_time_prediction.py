"""
Step 2: Predict an anomaly BEFORE it starts, not just detect it while it's happening.

Key idea: Step 1's label was `is_anomaly` (1 during the anomaly itself).
Step 2 introduces a NEW label, `will_anomalize`, which is 1 for the
LEAD_SECONDS window immediately BEFORE each anomaly's onset, and 0
everywhere else (including during the anomaly itself and in ordinary
normal data). We then train a classifier to distinguish "about to go
anomalous" from "normal", using only pre-onset data as positives.

Honest limitation baked into the evaluation, on purpose:
    This dataset only has 3 anomaly occurrences (see Step 1's block
    detection). That is nowhere near enough to prove a model
    generalizes to *unseen* anomaly instances. So instead of a random
    train/test split (which could leak precursor-shape information
    across blocks that are only a few hours apart), we use
    LEAVE-ONE-BLOCK-OUT cross-validation: train on 2 of the 3 anomaly
    precursor windows, test on the 1 held-out block, repeat 3 times.
    This is the most honest evaluation this dataset supports, and you
    should say so explicitly in a defense -- it demonstrates you
    understand the difference between "detects early on data it has
    effectively seen" and "generalizes to new anomaly instances".
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, roc_auc_score
import matplotlib.pyplot as plt

SCORED_CSV_PATH = "outputs/step1_scored_cpu_user.csv"
WINDOW_SIZE = 30          # same window as Step 1, in samples (30 samples * 30s = 15 min)
LEAD_SECONDS = 1800       # how far before onset counts as "should have predicted this" (30 min)
SAMPLE_INTERVAL_SECONDS = 30
RANDOM_STATE = 42


def windowed_features(values: np.ndarray, window_size: int) -> np.ndarray:
    """Same feature engineering as Step 1: mean, std, min, max, slope per trailing window."""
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
    """
    Identify contiguous runs of is_anomaly==1 as separate 'blocks' (separate
    anomaly occurrences), and record each block's onset timestamp.
    """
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
    """
    will_anomalize = 1 for points in [onset - lead_seconds, onset), i.e. the
    window immediately preceding each anomaly's start. 0 everywhere else,
    including during the anomaly itself (that's a different problem -- Step 1
    already solves detection-during).
    """
    label = np.zeros(len(df), dtype=int)
    ts = df["timestamp"].values
    for b in blocks:
        onset = b["onset_ts"]
        lead_start = onset - lead_seconds
        mask = (ts >= lead_start) & (ts < onset)
        label[mask] = 1
    return label


def main():
    print(f"Loading scored series from {SCORED_CSV_PATH}")
    df = pd.read_csv(SCORED_CSV_PATH).sort_values("timestamp").reset_index(drop=True)

    blocks = find_anomaly_blocks(df)
    print(f"\nFound {len(blocks)} distinct anomaly occurrences:")
    for b in blocks:
        duration_min = (b["end_ts"] - b["onset_ts"]) / 60
        print(f"  block {b['block_id']}: onset={b['onset_ts']}, "
              f"duration={duration_min:.1f} min, n_points={b['n_points']}")

    will_anomalize = build_lead_label(df, blocks, LEAD_SECONDS)
    print(f"\nLead-time positive samples created: {will_anomalize.sum()} "
          f"(should be ~{len(blocks)} * {LEAD_SECONDS // SAMPLE_INTERVAL_SECONDS} = "
          f"{len(blocks) * (LEAD_SECONDS // SAMPLE_INTERVAL_SECONDS)})")

    print("\nBuilding windowed features...")
    X = windowed_features(df["value"].values, WINDOW_SIZE)

    # Exclude the anomaly's own points entirely from training/eval --
    # we are only trying to distinguish "pre-onset" from "ordinary normal",
    # not re-solve detection-during-the-anomaly (that's Step 1's job).
    not_during_anomaly = df["is_anomaly"].values == 0
    ts = df["timestamp"].values

    results = []
    for held_out in blocks:
        held_out_id = held_out["block_id"]
        train_mask = not_during_anomaly.copy()
        test_mask = not_during_anomaly.copy()

        # crude but clean split: assign each row to test if it's within +-2hr
        # of the held-out block's onset, else train. This keeps the held-out
        # block's local context (and its precursor window) entirely in test,
        # and keeps other blocks' precursor windows entirely in train.
        window_radius = 2 * 3600
        near_held_out = (np.abs(ts - held_out["onset_ts"]) <= window_radius)
        train_mask &= ~near_held_out
        test_mask &= near_held_out

        X_train, y_train = X[train_mask], will_anomalize[train_mask]
        X_test, y_test = X[test_mask], will_anomalize[test_mask]

        if y_train.sum() == 0 or y_test.sum() == 0:
            print(f"Skipping block {held_out_id}: not enough positive samples in split.")
            continue

        clf = RandomForestClassifier(
            n_estimators=200, class_weight="balanced", random_state=RANDOM_STATE
        )
        clf.fit(X_train, y_train)
        y_scores = clf.predict_proba(X_test)[:, 1]
        y_pred = (y_scores >= 0.5).astype(int)

        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        auc = roc_auc_score(y_test, y_scores) if len(set(y_test)) > 1 else float("nan")

        # how early, on average, did we first fire before the actual onset?
        test_ts = ts[test_mask]
        fired_mask = y_pred == 1
        fired_before_onset = test_ts[fired_mask & (test_ts < held_out["onset_ts"])]
        if len(fired_before_onset) > 0:
            earliest_fire = fired_before_onset.min()
            lead_achieved_min = (held_out["onset_ts"] - earliest_fire) / 60
        else:
            lead_achieved_min = 0.0

        print(f"\n--- Held-out block {held_out_id} (onset={held_out['onset_ts']}) ---")
        print(f"  Precision: {precision:.3f}  Recall: {recall:.3f}  AUC-ROC: {auc:.3f}")
        print(f"  Earliest correct pre-onset alert: {lead_achieved_min:.1f} min before onset "
              f"(target lead time: {LEAD_SECONDS/60:.0f} min)")

        results.append({
            "block_id": held_out_id, "precision": precision, "recall": recall,
            "auc": auc, "lead_achieved_min": lead_achieved_min
        })

    print("\n=== Summary across held-out blocks ===")
    res_df = pd.DataFrame(results)
    print(res_df.to_string(index=False))
    print(f"\nMean precision: {res_df['precision'].mean():.3f}")
    print(f"Mean recall:    {res_df['recall'].mean():.3f}")
    print(f"Mean lead time achieved: {res_df['lead_achieved_min'].mean():.1f} min "
          f"(target: {LEAD_SECONDS/60:.0f} min)")

    print("\nReminder: this is leave-one-block-out with only 3 blocks total.")
    print("This tells you whether the precursor pattern the model learned from")
    print("2 anomalies transfers to a 3rd -- it does NOT tell you it will")
    print("generalize to anomaly types or systems never seen at all.")


if __name__ == "__main__":
    main()