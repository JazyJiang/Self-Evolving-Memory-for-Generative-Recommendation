#!/bin/bash
set -e

# 设置基础变量（脚本需在 RQ-VAE 目录下执行）
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
REPO_ROOT="$(cd .. && pwd)"
DATASET="Toys_and_Games"
EMB_PATH="${REPO_ROOT}/data/info/${DATASET}_item_emb.npy"
CKPT_DIR="./checkpoints/"
INDEX_OUTPUT_DIR="${REPO_ROOT}/data/info/"

# 检查物品向量文件是否存在
if [ ! -f "$EMB_PATH" ]; then
    echo "错误：找不到物品 Embedding 文件: $EMB_PATH"
    echo "请先运行: python data/generate_item_embeddings.py [--use_tfidf]"
    exit 1
fi

mkdir -p "$CKPT_DIR"
mkdir -p "$INDEX_OUTPUT_DIR"

echo "开始第一阶段：训练 RQ-VAE 模型..."
python main.py \
    --dataset "$DATASET" \
    --data_path "$EMB_PATH" \
    --ckpt_dir "$CKPT_DIR" \
    --epochs 500 \
    --batch_size 1024 \
    --e_dim 32 \
    --num_emb_list 256 256 256 256 \
    --lr 1e-3

echo "第一阶段完成！"

echo "开始第二阶段：生成物品语义 ID 索引 (Indices)..."
# 查找最新子目录下的 best_collision_model.pth（main.py 会创建 checkpoints/Toys_and_Games/<datetime>/）
BEST_CKPT=$(ls -t "${CKPT_DIR}${DATASET}"/*/best_collision_model.pth 2>/dev/null | head -1)
if [ -z "$BEST_CKPT" ] || [ ! -f "$BEST_CKPT" ]; then
    echo "错误：未找到训练好的模型权重 best_collision_model.pth"
    exit 1
fi

echo "使用模型权重: $BEST_CKPT"
python generate_indices_sk.py \
    --ckpt_path "$BEST_CKPT" \
    --data_path "$EMB_PATH" \
    --output_path "${INDEX_OUTPUT_DIR}${DATASET}_index.json" \
    --device "cuda:0"

echo "所有流程已完成！语义 ID 索引已保存至: ${INDEX_OUTPUT_DIR}${DATASET}_index.json"