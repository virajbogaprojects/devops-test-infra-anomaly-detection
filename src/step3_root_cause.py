"""
Step 3: Root-cause analysis via multivariate correlation.

The paper only ever looks at ONE metric at a time. Both domain experts
interviewed for the paper said correlations *between* metrics matter for
diagnosing *why* something went wrong -- but the paper explicitly leaves
this as future work (Section VII-C). This script is a first attempt at
that gap.

Approach:
  1. For each known CPU-User anomaly window (from Step 1/2's block detection),
     look at a surrounding time range across ALL 24 raw metrics on the same
     system.
  2. For each metric, compute how anomalous it was in that window relative
     to its own normal behavior (a simple z-score against that metric's
     own baseline distribution -- NOT the CPU-User detector, since different
     metrics have wildly different scales and units).
  3. Keep metrics whose z-score during the window exceeds a threshold --
     these are "also anomalous" metrics, forming a correlated cluster.
  4. For each metric in that cluster, find the timestamp where IT first
     crossed its own anomaly threshold. Rank the cluster by onset time.
     The earliest-crossing metric is the root-cause candidate.
  5. Map the resulting fingerprint (ordered list of metrics) to a
     human-readable explanation using a small hand-authored rule table --
     NOT a generative model. This is a deliberate design choice: we are
     not claiming the model understands causality, only that it matches
     a fingerprint to a pattern a human already characterized.
"""

import numpy as np
import pandas as pd

RAW_DATA_PATH = "data/labeled-dataset/data/raw/system-14.csv"
ANOMALY_ONSETS = [2318970, 2327730, 2334630]   # from Step 1/2's block detection on CPU-User
CONTEXT_BEFORE_SECONDS = 3 * 3600              # look up to 3 hours before onset
CONTEXT_AFTER_SECONDS = 1 * 3600               # and up to 1 hour after
Z_THRESHOLD = 2.5                              # metric counts as "also anomalous" above this
METRICS_TO_SKIP = {
    "timestamp", "server-up",
    # documented as constant in the paper's Table 1 -- their near-zero
    # variance makes z-scores blow up on pure measurement noise (confirmed:
    # sys-mem-total has only 2 unique values, differing by one memory page).
    "sys-mem-total", "sys-mem-swap-total",
}

# Small hand-authored fingerprint -> explanation table.
# Keyed by a frozenset of the metrics involved (order-independent match);
# in a real system this would grow with more observed fingerprints.
RULE_TABLE = [
    {
        "metrics": {"cpu-user", "cpu-iowait", "load-15m"},
        "explanation": (
            "CPU-bound contention: cpu-user climbing alongside cpu-iowait and "
            "load-15m suggests the system is both compute- and I/O-bound at once "
            "-- consistent with a process consuming CPU while also waiting on disk "
            "or network. Suggested action: check for a stuck or runaway test job; "
            "inspect disk I/O concurrently with CPU."
        ),
    },
    {
        "metrics": {"sys-mem-available", "cpu-iowait"},
        "explanation": (
            "Memory pressure pattern: falling sys-mem-available alongside rising "
            "cpu-iowait is consistent with the system swapping or thrashing. "
            "Suggested action: check for a memory leak in the process under test; "
            "consider restarting the service or increasing available memory."
        ),
    },
    {
        "metrics": {"cpu-user"},
        "explanation": (
            "Isolated CPU-user elevation with no correlated memory or I/O signal: "
            "consistent with a CPU-intensive but otherwise healthy workload (e.g. "
            "a legitimate compute-heavy test). Suggested action: verify this "
            "matches an expected test phase before treating it as a fault."
        ),
    },
]


def zscore_anomalous_metrics(df: pd.DataFrame, window_start: int, window_end: int) -> pd.DataFrame:
    """
    For each metric, compute a z-score of the window's mean value relative to
    that metric's own overall mean/std (excluding the window itself, to avoid
    the window inflating its own baseline). Return metrics whose |z| exceeds
    Z_THRESHOLD, sorted by the timestamp each metric FIRST crosses that
    threshold within the window (earliest = root-cause candidate).
    """
    metrics = [c for c in df.columns if c not in METRICS_TO_SKIP]
    window_df = df[(df["timestamp"] >= window_start) & (df["timestamp"] <= window_end)]
    baseline_df = df[(df["timestamp"] < window_start) | (df["timestamp"] > window_end)]

    rows = []
    for metric in metrics:
        baseline_mean = baseline_df[metric].mean()
        baseline_std = baseline_df[metric].std()
        if baseline_std < 1e-9:
            continue  # constant metric (e.g. sys-mem-total), can't be anomalous

        window_vals = window_df[metric].values
        window_ts = window_df["timestamp"].values
        z_scores = (window_vals - baseline_mean) / baseline_std

        crossing_idx = np.where(np.abs(z_scores) >= Z_THRESHOLD)[0]
        if len(crossing_idx) == 0:
            continue

        first_cross_ts = window_ts[crossing_idx[0]]
        peak_z = np.abs(z_scores).max()
        rows.append({
            "metric": metric,
            "first_cross_ts": first_cross_ts,
            "peak_abs_zscore": peak_z,
        })

    result = pd.DataFrame(rows)
    if len(result):
        result = result.sort_values("first_cross_ts").reset_index(drop=True)
    return result


def match_rule(anomalous_metrics: set) -> str:
    """Find the best-matching rule: prefer the rule whose metric set is a subset
    of what we observed and covers the most of it (most specific match wins)."""
    best = None
    best_overlap = 0
    for rule in RULE_TABLE:
        if rule["metrics"].issubset(anomalous_metrics):
            overlap = len(rule["metrics"])
            if overlap > best_overlap:
                best = rule
                best_overlap = overlap
    if best is None:
        return ("No matching rule in the lookup table for this fingerprint. "
                "This is exactly the kind of gap that would need a domain expert "
                "to characterize and add as a new rule -- the table is meant to "
                "grow over time, not to be exhaustive on day one.")
    return best["explanation"]


def main():
    print(f"Loading raw multivariate data from {RAW_DATA_PATH}")
    df = pd.read_csv(RAW_DATA_PATH).sort_values("timestamp").reset_index(drop=True)
    print(f"Loaded {len(df)} rows, {len(df.columns) - 1} metrics.\n")

    for onset in ANOMALY_ONSETS:
        window_start = onset - CONTEXT_BEFORE_SECONDS
        window_end = onset + CONTEXT_AFTER_SECONDS

        print(f"{'=' * 70}")
        print(f"Anomaly onset: {onset}  (window: [{window_start}, {window_end}])")
        print(f"{'=' * 70}")

        result = zscore_anomalous_metrics(df, window_start, window_end)

        if len(result) == 0:
            print("No other metrics crossed the anomaly threshold in this window.")
            continue

        print("Metrics that also went anomalous in this window, ranked by onset order:")
        print(result.to_string(index=False))

        root_cause_candidate = result.iloc[0]["metric"]
        print(f"\nRoot-cause candidate (earliest to cross threshold): {root_cause_candidate}")

        anomalous_set = set(result["metric"])
        explanation = match_rule(anomalous_set)
        print(f"\nFingerprint match / suggested explanation:\n{explanation}\n")


if __name__ == "__main__":
    main()