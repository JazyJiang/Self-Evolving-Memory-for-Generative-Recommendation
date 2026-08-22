#!/bin/bash
set -euo pipefail
# ============================================================
# Same as setup_data.sh but SKIPS Step 1 (wget download).
# Raw JSON files must already exist in raw_data/.
# Usage: bash scripts/setup_data_nodownload.sh <dataset> [device]
# ============================================================

DATASET=${1:?Usage: bash scripts/setup_data_nodownload.sh <dataset> [device]}
DEVICE=${2:-cuda:0}

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RAW_DIR="$REPO_ROOT/raw_data"
DATA_DIR="$REPO_ROOT/data"
INFO_DIR="$DATA_DIR/info"

mkdir -p "$INFO_DIR"

case $DATASET in
    Toys_and_Games)   ST_YEAR=2016; ST_MONTH=10; ED_YEAR=2018; ED_MONTH=11 ;;
    Video_Games)      ST_YEAR=2012; ST_MONTH=10; ED_YEAR=2018; ED_MONTH=11 ;;
    CDs_and_Vinyl)    ST_YEAR=2014; ST_MONTH=10; ED_YEAR=2018; ED_MONTH=11 ;;
    Books)            ST_YEAR=2017; ST_MONTH=10; ED_YEAR=2018; ED_MONTH=11 ;;
    *)  echo "Unknown dataset: $DATASET"; exit 1 ;;
esac

TIME_RANGE="${ST_YEAR}-${ST_MONTH}-${ED_YEAR}-${ED_MONTH}"
FULL_NAME="${DATASET}_5_${TIME_RANGE}"

# ── Verify raw files exist ──
if [ ! -f "$RAW_DIR/${DATASET}.json" ]; then
    echo "Error: $RAW_DIR/${DATASET}.json not found."
    echo "Please download it from: https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/categoryFiles/${DATASET}.json.gz"
    exit 1
fi
if [ ! -f "$RAW_DIR/meta_${DATASET}.json" ]; then
    echo "Error: $RAW_DIR/meta_${DATASET}.json not found."
    echo "Please download it from: https://mcauleylab.ucsd.edu/public_datasets/data/amazon_v2/metaFiles2/meta_${DATASET}.json.gz"
    exit 1
fi

echo "=========================================="
echo " Dataset: $DATASET"
echo " Time range: $TIME_RANGE"
echo " Device: $DEVICE"
echo "=========================================="

# ── Step 1: Process data (temporal split + K-core + PESO block JSON) ──
echo "[Step 1/7] Processing data (temporal split + K-core + PESO block JSON)..."
cd "$REPO_ROOT/data"
python 0_process.py --category "$DATASET" --K 5 \
    --st_year $ST_YEAR --st_month $ST_MONTH \
    --ed_year $ED_YEAR --ed_month $ED_MONTH

# ── Step 2: Generate test groups ──
echo "[Step 2/7] Generating test groups..."
python 1_generate_group.py --data_root "$DATA_DIR" --dataset "${FULL_NAME}"

# ── Step 3: Generate user-group map ──
echo "[Step 3/7] Generating user-group map..."
python 2_generate_user_group_map.py --data_root "$DATA_DIR" --dataset_name "${FULL_NAME}" --n_groups 5

# ── Step 4: Generate Replay-TIGER mixed data (D1-D3) ──
echo "[Step 4/7] Generating Replay-TIGER mixed data..."
python 2_generate_Replay-TIGER_data.py --data_root "$DATA_DIR" --output_root "$DATA_DIR" --max_train_stage 3 --dataset "$DATASET"

# ── Step 5: Ensure T5 model is available ──
echo "[Step 5/7] Checking / downloading T5-small model..."
python << DLEOF
from transformers import T5EncoderModel, T5Tokenizer
T5EncoderModel.from_pretrained("google-t5/t5-small")
T5Tokenizer.from_pretrained("google-t5/t5-small")
print("  T5-small model ready")
DLEOF

# ── Step 6: Generate T5 embeddings ──
echo "[Step 6/7] Generating item embeddings with T5..."
TDCB_PATH="${INFO_DIR}/${FULL_NAME}_combine_tdcb_maps.npy"
EMB_PATH="${INFO_DIR}/${DATASET}.emb-t5-tdcb.npy"

if [ ! -f "$EMB_PATH" ]; then
    cd "$REPO_ROOT/RQ-VAE"
    python generate_embeddings.py \
        --tdcb_path "$TDCB_PATH" \
        --output_path "$EMB_PATH" \
        --model_name google-t5/t5-small \
        --batch_size 128 --device "$DEVICE"
else
    echo "  Embeddings already exist, skipping"
fi

# ── Step 7: Train RQ-VAE + generate TIGER index ──
echo "[Step 7/7] Training RQ-VAE and generating TIGER index..."
INDEX_PATH="${INFO_DIR}/${DATASET}.TIGER-index.json"

if [ ! -f "$INDEX_PATH" ]; then
    cd "$REPO_ROOT/RQ-VAE"
    python main.py \
        --num_emb_list 256 256 256 256 \
        --sk_epsilons 0.0 0.0 0.0 0.003 \
        --device "$DEVICE" \
        --data_path "$EMB_PATH" \
        --dataset "$DATASET" \
        --batch_size 480
else
    echo "  TIGER index already exists, skipping"
fi

echo ""
echo "=========================================="
echo " Setup complete for $DATASET!"
echo " Data: $DATA_DIR/D0/ ~ D4/"
echo " Index: $INDEX_PATH"
echo "=========================================="
