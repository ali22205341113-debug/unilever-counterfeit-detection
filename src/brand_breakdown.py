import csv
from collections import defaultdict
from pathlib import Path
import numpy as np

from config import METRICS_DIR


def detect_brand(filepath_str: str) -> str:
    low = filepath_str.lower()
    for b in ["dove", "closeup", "close_up", "ponds", "pond", "pepsodent"]:
        if b in low:
            if b in ("closeup", "close_up"):
                return "close_up"
            if b in ("ponds", "pond"):
                return "ponds"
            return b
    return "other"


def main():
    pred_csv = METRICS_DIR / "resnet50_test_predictions.csv"
    sim_csv = METRICS_DIR / "resnet50_similarity_scores.csv"

    if not pred_csv.exists() or not sim_csv.exists():
        print("Missing prediction or similarity CSV files in:", METRICS_DIR)
        return

    sim_map = {}
    with sim_csv.open("r", encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            sim_map[row["test_file"]] = (
                float(row["proto_cosine_sim"]),
                float(row["max_genuine_cosine_sim"]),
            )

    grouped = defaultdict(list)
    with pred_csv.open("r", encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            f_path = row["test_file"] if "test_file" in row else row["filepath"]
            brand = detect_brand(f_path)
            true_lbl = row["true_label"]
            correct = int(row["correct"])
            prob_fake = float(row["prob_counterfeit"])
            p_sim, m_sim = sim_map.get(f_path, (np.nan, np.nan))
            grouped[(brand, true_lbl)].append((correct, prob_fake, p_sim, m_sim))

    print("=== PER-BRAND & CLASS BREAKDOWN (TEST SET) ===")
    print(f"{'Brand':<12} {'TrueClass':<12} {'Count':>5} {'Acc':>7} {'AvgFakeProb':>12} {'AvgProtoSim':>12} {'AvgMaxSim':>10}")
    print("-" * 76)

    for (brand, true_lbl) in sorted(grouped.keys()):
        items = grouped[(brand, true_lbl)]
        cnt = len(items)
        acc = np.mean([x[0] for x in items])
        avg_pf = np.mean([x[1] for x in items])
        avg_ps = np.nanmean([x[2] for x in items])
        avg_ms = np.nanmean([x[3] for x in items])
        print(f"{brand:<12} {true_lbl:<12} {cnt:>5} {acc:>7.4f} {avg_pf:>12.4f} {avg_ps:>12.4f} {avg_ms:>10.4f}")


if __name__ == "__main__":
    main()
