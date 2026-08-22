import argparse
import os
import random
from typing import Dict, List, Tuple

import pandas as pd


def discover_stage_csv(data_root: str, stage_id: int, dataset: str) -> str:
    stage_dir = os.path.join(data_root, f"D{stage_id}")
    if not os.path.isdir(stage_dir):
        raise FileNotFoundError(f"Stage directory not found: {stage_dir}")

    prefix = f"{dataset}_"
    for name in os.listdir(stage_dir):
        if name.startswith(prefix) and name.endswith(".csv"):
            return os.path.join(stage_dir, name)

    raise FileNotFoundError(f"No CSV found for dataset '{dataset}' in {stage_dir}")


def allocate_evenly(total: int, parts: int) -> List[int]:
    base = total // parts
    rem = total % parts
    quotas = [base] * parts
    for i in range(rem):
        quotas[i] += 1
    return quotas


def sample_history_evenly(
    history_dfs: List[pd.DataFrame], sample_total: int, seed: int
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    if not history_dfs:
        return pd.DataFrame(), {}

    quotas = allocate_evenly(sample_total, len(history_dfs))
    sampled_parts = []
    stats = {}
    rng = random.Random(seed)

    for idx, (hist_df, quota) in enumerate(zip(history_dfs, quotas)):
        stage_name = f"D{idx}"
        if quota <= 0:
            stats[stage_name] = 0
            continue
        replace = quota > len(hist_df)
        sampled = hist_df.sample(
            n=quota,
            replace=replace,
            random_state=rng.randint(0, 10**9),
        )
        sampled_parts.append(sampled)
        stats[stage_name] = len(sampled)

    if not sampled_parts:
        return pd.DataFrame(columns=history_dfs[0].columns), stats
    return pd.concat(sampled_parts, ignore_index=True), stats


def build_replay_for_stage(data_root: str, stage_id: int, output_root: str, seed: int, dataset: str) -> None:
    current_csv = discover_stage_csv(data_root, stage_id, dataset)
    current_df = pd.read_csv(current_csv)
    current_size = len(current_df)

    history_dfs = []
    for hist_stage in range(stage_id):
        hist_csv = discover_stage_csv(data_root, hist_stage, dataset)
        history_dfs.append(pd.read_csv(hist_csv))

    sampled_history_df, stats = sample_history_evenly(
        history_dfs=history_dfs,
        sample_total=current_size,
        seed=seed + stage_id,
    )

    merged_df = pd.concat([sampled_history_df, current_df], ignore_index=True)
    if "timestamp" not in merged_df.columns:
        raise KeyError("Missing `timestamp` column in merged replay dataset.")

    merged_df = merged_df.sort_values(by="timestamp", kind="mergesort").reset_index(drop=True)

    out_dir = os.path.join(output_root, f"Replay-TIGER_D{stage_id}")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, os.path.basename(current_csv))
    merged_df.to_csv(out_path, index=False)

    print(f"\n=== Replay-TIGER D{stage_id} ===")
    print(f"current_file: {current_csv}")
    print(f"output_file : {out_path}")
    print(f"current_size: {current_size}")
    print(f"history_sample_total: {len(sampled_history_df)}")
    print(f"merged_size : {len(merged_df)}")
    print(f"sampling_breakdown: {stats}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Replay-TIGER mixed datasets for D1-D3.")
    parser.add_argument(
        "--data_root",
        type=str,
        default=".",
        help="Root directory containing D0-D4 folders.",
    )
    parser.add_argument(
        "--output_root",
        type=str,
        default=".",
        help="Where Replay-TIGER_D* folders will be written.",
    )
    parser.add_argument(
        "--max_train_stage",
        type=int,
        default=3,
        help="Maximum training stage to generate replay data for. Default=3 (D1-D3).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Dataset name prefix (e.g., Video_Games, Toys_and_Games).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.max_train_stage < 1:
        raise ValueError("--max_train_stage must be >= 1")

    for stage_id in range(1, args.max_train_stage + 1):
        build_replay_for_stage(
            data_root=args.data_root,
            stage_id=stage_id,
            output_root=args.output_root,
            seed=args.seed,
            dataset=args.dataset,
        )


if __name__ == "__main__":
    main()
