import pandas as pd
import ast
import os


def count_history_length(history_str):
    """Safely parse history field and return length"""
    try:
        items = ast.literal_eval(history_str)
        return len(items) if isinstance(items, list) else 0
    except Exception:
        return 0


def group_test_by_prev_period(
    prev_period_path,
    curr_period_path,
    k=5,
    output_dir=None,
    dataset_name=None,
):
    """
    For period D_t: bucket users by **activity proxy** from D_{t-1}, label 1..k.

    After +1: **user_group 1 = most active**, **k = least active** among users in D_t
    (sort by prev_interactions descending, then qcut on row order).
    """

    # ===== load data =====
    prev_df = pd.read_csv(prev_period_path)
    curr_df = pd.read_csv(curr_period_path)

    # ===== 1️⃣ user popularity from D_{t-1} =====
    prev_df["history_len"] = prev_df["history_item_id"].apply(count_history_length)

    user_pop = (
        prev_df.groupby("user_id")["history_len"]
        .max()
        .rename("prev_interactions")
        .reset_index()
    )

    # ===== 2️⃣ users appearing in D_t =====
    curr_users = pd.DataFrame({"user_id": curr_df["user_id"].unique()})
    user_df = curr_users.merge(user_pop, on="user_id", how="left")
    user_df["prev_interactions"] = user_df["prev_interactions"].fillna(0)

    # ===== 3️⃣ quantile grouping by popularity =====
    user_df = user_df.sort_values(
        "prev_interactions", ascending=False
    ).reset_index(drop=True)

    user_df["user_group"] = (
        pd.qcut(user_df.index, q=k, labels=False, duplicates="drop") + 1
    )

    # ===== 4️⃣ apply grouping to D_t interactions =====
    curr_df = curr_df.merge(
        user_df[["user_id", "user_group"]],
        on="user_id",
        how="left",
    )

    # ===== 5️⃣ write grouped test files =====
    if output_dir is None:
        base = os.path.join(os.path.dirname(curr_period_path), "groups")
        if dataset_name:
            output_dir = os.path.join(base, dataset_name)
        else:
            output_dir = base
    os.makedirs(output_dir, exist_ok=True)

    for g in sorted(curr_df["user_group"].dropna().unique()):
        subset = curr_df[curr_df["user_group"] == g].drop(columns=["user_group"])
        out_path = os.path.join(output_dir, f"test_user_group{int(g)}.csv")
        subset.to_csv(out_path, index=False)
        print(f"✅ D_t group {g}: {len(subset)} rows → {out_path}")

    return user_df[["user_id", "user_group"]]


import argparse

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, required=True,
                        help="CSV filename stem, e.g. Toys_and_Games_5_2016-10-2018-11")
    parser.add_argument("--data_root", type=str, default="./data")
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    dataset_name = args.dataset.split("_5_")[0]

    for t in range(1, 5):
        prev_path = f"{args.data_root}/D{t-1}/{args.dataset}.csv"
        curr_path = f"{args.data_root}/D{t}/{args.dataset}.csv"

        print(f"\n=== Grouping D{t} using D{t-1} ({dataset_name}) ===")
        group_test_by_prev_period(
            prev_period_path=prev_path,
            curr_period_path=curr_path,
            k=args.k,
            dataset_name=dataset_name,
        )