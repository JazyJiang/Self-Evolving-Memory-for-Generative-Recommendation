"""Extract CL Sweep results -> per-stage + AVG, format for paper.

Usage:
  python extract_cl_results.py                                  # all datasets, all labels in result.jsonl
  python extract_cl_results.py --dataset Toys_and_Games         # one dataset
  python extract_cl_results.py --label peso                     # one method
  python extract_cl_results.py --metric NDCG@20                 # default R@20
  python extract_cl_results.py --format latex                   # paper-ready row
"""
import argparse, json, os
from pathlib import Path

LOG_ROOT = Path("./log")
STAGES = ["D0>D1", "D1>D2", "D2>D3", "D3>D4"]

def load_latest(path, label):
    """Return the *latest* result.jsonl entry for given label, or None."""
    if not path.exists(): return None
    hit = None
    with open(path) as f:
        for line in f:
            try: d = json.loads(line)
            except: continue
            if d.get("label") == label:
                hit = d  # keep overwriting -> last wins
    return hit

def avg_metric(test_results, stage, metric):
    vals = []
    for g in range(1, 6):
        key = f"test_user_group{g}"
        if key in test_results and stage in test_results[key]:
            vals.append(test_results[key][stage].get(metric, 0.0))
    return sum(vals) / len(vals) if vals else float("nan")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=None,
                    help="Single dataset name (full, e.g. Toys_and_Games). Default = all 3.")
    ap.add_argument("--label", default=None,
                    help="Single label/method (e.g. peso). Default = all labels found.")
    ap.add_argument("--metric", default="recall@20",
                    help="Metric key in result.jsonl (recall@5/10/20, NDCG@5/10/20). Default recall@20.")
    ap.add_argument("--format", default="table", choices=["table","latex","tsv"],
                    help="table = human, latex = & sep w/ \\\\, tsv = tab-sep for sheet paste.")
    args = ap.parse_args()

    datasets = [args.dataset] if args.dataset else ["Toys_and_Games","Video_Games","CDs_and_Vinyl"]

    # 1) Collect all unique labels if not specified
    all_rows = []  # list of (ds, label, [per-stage vals], avg)
    for ds in datasets:
        path = LOG_ROOT / ds / "delta_set_sweep" / "result.jsonl"
        if not path.exists():
            print(f"[warn] missing {path}"); continue
        labels = [args.label] if args.label else sorted({json.loads(l).get("label","?")
                                                          for l in open(path) if l.strip()})
        for lbl in labels:
            d = load_latest(path, lbl)
            if d is None: continue
            tr = d["metrics"]["test_results"]
            per_stage = [avg_metric(tr, s, args.metric) for s in STAGES]
            avg = sum(per_stage)/len(per_stage)
            all_rows.append((ds, lbl, per_stage, avg))

    # 2) Format
    if args.format == "table":
        print(f"# metric = {args.metric}")
        hdr_ds="dataset"; hdr_lbl="label"; hdr_avg="AVG"; print(f"{hdr_ds:<18} {hdr_lbl:<10} " + " ".join(f"{s:>8}" for s in STAGES) + f" {hdr_avg:>8}")
        print("-"*70)
        for ds, lbl, ps, avg in all_rows:
            cells = " ".join(f"{v:>8.4f}" for v in ps)
            print(f"{ds:<18} {lbl:<10} {cells} {avg:>8.4f}")
    elif args.format == "latex":
        print(f"% metric = {args.metric}")
        for ds, lbl, ps, avg in all_rows:
            cells = " & ".join(f"{v:.4f}" for v in ps)
            print(f"{ds} & {lbl} & {cells} & {avg:.4f} \\\\")
    elif args.format == "tsv":
        print("dataset\tlabel\t" + "\t".join(STAGES) + "\tAVG")
        for ds, lbl, ps, avg in all_rows:
            cells = "\t".join(f"{v:.4f}" for v in ps)
            print(f"{ds}\t{lbl}\t{cells}\t{avg:.4f}")

if __name__ == "__main__":
    main()
