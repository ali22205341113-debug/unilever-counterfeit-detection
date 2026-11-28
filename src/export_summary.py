import csv
from collections import defaultdict
from pathlib import Path
import numpy as np

from config import CHECKPOINT_DIR, METRICS_DIR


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
    ckpt_path = CHECKPOINT_DIR / "best_resnet50_classifier.pt"

    if not pred_csv.exists() or not sim_csv.exists():
        print("Missing required CSV files in:", METRICS_DIR)
        return

    sim_map = {}
    all_gen_proto, all_fake_proto = [], []
    with sim_csv.open("r", encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            ps = float(row["proto_cosine_sim"])
            ms = float(row["max_genuine_cosine_sim"])
            sim_map[row["test_file"]] = (ps, ms)
            if row["true_label"] == "genuine":
                all_gen_proto.append(ps)
            else:
                all_fake_proto.append(ps)

    total, correct_cnt = 0, 0
    grouped = defaultdict(list)
    with pred_csv.open("r", encoding="utf-8") as fp:
        for row in csv.DictReader(fp):
            f_path = row["test_file"] if "test_file" in row else row["filepath"]
            total += 1
            corr = int(row["correct"])
            correct_cnt += corr
            brand = detect_brand(f_path)
            true_lbl = row["true_label"]
            prob_fake = float(row["prob_counterfeit"])
            p_sim, m_sim = sim_map.get(f_path, (np.nan, np.nan))
            grouped[(brand, true_lbl)].append((corr, prob_fake, p_sim, m_sim))

    lines = []
    lines.append("UNILEVER COUNTERFEIT DETECTION - FINAL SUMMARY")
    lines.append("=" * 52)
    lines.append(f"Checkpoint             : {ckpt_path}")
    lines.append(f"Test Samples Evaluated : {total}")
    lines.append(f"Correct Predictions    : {correct_cnt}/{total} ({correct_cnt / max(total, 1):.4f})")
    if all_gen_proto:
        lines.append(f"Genuine ProtoSim Mean  : {np.mean(all_gen_proto):.4f} (min={np.min(all_gen_proto):.4f}, max={np.max(all_gen_proto):.4f})")
    if all_fake_proto:
        lines.append(f"Counterfeit ProtoSim   : {np.mean(all_fake_proto):.4f} (min={np.min(all_fake_proto):.4f}, max={np.max(all_fake_proto):.4f})")
    lines.append("")
    lines.append("BRAND & CLASS BREAKDOWN:")
    lines.append(f"{'Brand':<12} {'Class':<12} {'N':>4} {'Acc':>7} {'FakeProb':>10} {'ProtoSim':>10} {'MaxSim':>8}")
    lines.append("-" * 68)
    for (brand, true_lbl) in sorted(grouped.keys()):
        items = grouped[(brand, true_lbl)]
        lines.append(
            f"{brand:<12} {true_lbl:<12} {len(items):>4} "
            f"{np.mean([x[0] for x in items]):>7.4f} "
            f"{np.mean([x[1] for x in items]):>10.4f} "
            f"{np.nanmean([x[2] for x in items]):>10.4f} "
            f"{np.nanmean([x[3] for x in items]):>8.4f}"
        )

    out_txt = METRICS_DIR / "final_research_summary.txt"
    out_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nSaved summary to: {out_txt}")


if __name__ == "__main__":
    main()
