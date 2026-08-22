"""
Generate item embeddings from titles using a sentence encoder or TF-IDF fallback.
Output is a .npy matrix of shape (n_items, dim) for RQ-VAE input.
Row i corresponds to item id i (rec_id).
"""
import argparse
import os
import numpy as np
from tqdm import tqdm

# Use domestic mirror for Hugging Face (must be set before importing HF libs)
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")


def encode_tfidf(titles, dim=384, max_features=2000):
    """Offline fallback: TF-IDF + random projection to fixed dim (no network)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.random_projection import GaussianRandomProjection
    vec = TfidfVectorizer(max_features=max_features, dtype=np.float32)
    X = vec.fit_transform(titles).toarray().astype(np.float32)
    if X.shape[1] < dim:
        proj = GaussianRandomProjection(n_components=dim, random_state=42)
        X = proj.fit_transform(X).astype(np.float32)
    elif X.shape[1] > dim:
        proj = GaussianRandomProjection(n_components=dim, random_state=42)
        X = proj.fit_transform(X).astype(np.float32)
    return X


def main():
    parser = argparse.ArgumentParser(description="Generate item embeddings from titles")
    parser.add_argument(
        "--info_dir",
        type=str,
        default=None,
        help="Directory containing *_item_map.npy and *_title_map.npy (default: same dir as this script)",
    )
    parser.add_argument(
        "--suffix",
        type=str,
        default="Toys_and_Games_5_2016-10-2018-11",
        help="Filename suffix for item_map and title_map, e.g. Toys_and_Games_5_2016-10-2018-11",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output .npy path (default: info_dir/Toys_and_Games_item_emb.npy)",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="sentence-transformers/all-MiniLM-L6-v2",
        help="Sentence transformer model name",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="Batch size for encoding",
    )
    parser.add_argument(
        "--use_tfidf",
        action="store_true",
        help="Use TF-IDF + random projection (offline, no download)",
    )
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    info_dir = args.info_dir if args.info_dir is not None else os.path.join(script_dir, "info")
    item_map_path = os.path.join(info_dir, f"{args.suffix}_item_map.npy")
    title_map_path = os.path.join(info_dir, f"{args.suffix}_title_map.npy")

    if not os.path.isfile(item_map_path):
        raise FileNotFoundError(f"Item map not found: {item_map_path}")
    if not os.path.isfile(title_map_path):
        raise FileNotFoundError(f"Title map not found: {title_map_path}")

    item_mappings = np.load(item_map_path, allow_pickle=True).item()
    title_map = np.load(title_map_path, allow_pickle=True).item()
    id2item = item_mappings["id2item"]
    recid2title = title_map["recid2title"]

    item_ids = sorted(id2item.keys(), key=lambda x: int(x))
    n_items = len(item_ids)
    titles = []
    for i in item_ids:
        title = recid2title.get(i, "unknown")
        if not isinstance(title, str):
            title = str(title) if title is not None else "unknown"
        titles.append(title)

    if args.use_tfidf:
        print(f"Encoding {n_items} item titles with TF-IDF + random projection (offline)")
        embeddings = encode_tfidf(titles, dim=384)
    else:
        from sentence_transformers import SentenceTransformer
        print(f"Encoding {n_items} item titles with model: {args.model} (HF_ENDPOINT={os.environ.get('HF_ENDPOINT', 'default')})")
        model = SentenceTransformer(args.model)
        embeddings = model.encode(
            titles,
            batch_size=args.batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
        )
        embeddings = np.asarray(embeddings, dtype=np.float32)

    if args.output is None:
        category = args.suffix.split("_5_")[0] if "_5_" in args.suffix else args.suffix.split("_")[0]
        output_path = os.path.join(info_dir, f"{category}_item_emb.npy")
    else:
        output_path = args.output

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    np.save(output_path, embeddings)
    print(f"Saved embeddings shape {embeddings.shape} to {output_path}")


if __name__ == "__main__":
    main()
