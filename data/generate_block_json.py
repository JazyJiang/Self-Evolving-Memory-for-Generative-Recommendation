"""
Generate PESO block JSON from existing D0-D4 CSV files (read-only on CSV).
Usage: python generate_block_json.py --data_root ./ --dataset Toys_and_Games_5_2016-10-2018-11
"""
import csv
import json
import os
import argparse


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", default="./", help="Root dir containing D0-D4/")
    parser.add_argument("--dataset", required=True, help="Dataset name e.g. Toys_and_Games_5_2016-10-2018-11")
    parser.add_argument("--category", required=True, help="Short category name e.g. Toys_and_Games")
    parser.add_argument("--num_blocks", type=int, default=5)
    args = parser.parse_args()

    # Collect per-user chronologically sorted item_id lists from all 5 CSV splits
    user_all_items = {}
    for i in range(args.num_blocks):
        csv_path = os.path.join(args.data_root, f"D{i}", f"{args.dataset}.csv")
        if not os.path.exists(csv_path):
            print(f"Warning: {csv_path} not found, skipping")
            continue
        with open(csv_path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                uid = row["user_id"]
                item_id = int(row["item_id"])
                if uid not in user_all_items:
                    user_all_items[uid] = []
                user_all_items[uid].append(item_id)

    print(f"Loaded {len(user_all_items)} users from {args.num_blocks} splits")

    # Split each user's items into N equal-ish consecutive blocks
    for block_id in range(args.num_blocks):
        block_json = {}
        for uid, items in user_all_items.items():
            n = len(items)
            block_size = max(1, n // args.num_blocks)
            start = block_id * block_size
            if block_id < args.num_blocks - 1:
                end = min((block_id + 1) * block_size, n)
            else:
                end = n
            if start >= n:
                continue
            block_json[uid] = {
                "previous_block": items[:start],
                "current_block": items[start:end],
            }
        out_path = os.path.join(
            args.data_root, f"D{block_id}",
            f"{args.category}.all.block_{block_id}.json")
        with open(out_path, 'w') as f:
            json.dump(block_json, f)
        print(f"Block {block_id}: {len(block_json)} users → {out_path}")

    print("Done.")


if __name__ == "__main__":
    main()
