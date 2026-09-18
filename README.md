# Self-Evolving Memory for Generative Recommendation

[![arXiv](https://img.shields.io/badge/arXiv-2609.15598-b31b1b.svg)](https://arxiv.org/abs/2609.15598)

**[CIKM 2026]** Official implementation of *Self-Evolving Memory for
Generative Recommendation* (LION), a continual-learning framework for
generative sequential recommendation.

**Paper:** [arXiv:2609.15598](https://arxiv.org/abs/2609.15598)

**Authors:** Xinyu Lin, Zhuosong Jiang, Zixiao Suo, Siqin Wang, Hanqing Zeng,
Hanchao Yu, Yinglong Xia, Jiang Zhang, Aashu Singh, Fei Liu, Wenjie Wang,
Fuli Feng, Yang Song, Qifan Wang, Tat-Seng Chua

## Citation

If you find this work useful, please cite:

```bibtex
@article{lin2026selfevolving,
  title   = {Self-Evolving Memory for Generative Recommendation},
  author  = {Lin, Xinyu and Jiang, Zhuosong and Suo, Zixiao and Wang, Siqin and
             Zeng, Hanqing and Yu, Hanchao and Xia, Yinglong and Zhang, Jiang and
             Singh, Aashu and Liu, Fei and Wang, Wenjie and Feng, Fuli and
             Song, Yang and Wang, Qifan and Chua, Tat-Seng},
  journal = {arXiv preprint arXiv:2609.15598},
  year    = {2026}
}
```

## Generative AI Disclosure

In line with the venue's policy on generative AI tools, the authors disclose
the following use of GenAI assistance during the preparation of this work:

- **Paper.** A general-purpose large language model was used for language
  polishing, grammatical correction, and minor restructuring of selected
  passages of the manuscript. All scientific claims, experimental design,
  results, analyses, and conclusions are the authors' own and have been
  verified by the authors.
- **Code.** A general-purpose large language model was used as a coding
  assistant for boilerplate generation (configuration parsing, logging
  scaffolding, multi-GPU sweep orchestration, result extraction utilities)
  and for refactoring suggestions. All core algorithmic implementations
  (Product-Key Memory, cross-attention routing, auxiliary prediction head,
  continual LoRA variants, baseline reproductions) were reviewed,
  integrated, and tested by the authors, who take full responsibility for
  the correctness of the released code.

No data, identifying information, or proprietary content was uploaded to
any third-party service in a way that would violate the venue's
double-blind review policy.

---

## 1. Overview

A T5-based generative sequential recommender extended with three
complementary mechanisms for the continual-learning setting:

- **Product-Key Memory (PKM).** Sparse, learnable key-value memory replacing
  selected decoder FFN layers, increasing model capacity without
  proportional compute cost.
- **Cross-Attention Routing.** Decoder layers attend to different windows of
  the user's history: early layers see the full sequence; later layers
  attend only to the most recent items.
- **Auxiliary Prediction Loss.** An auxiliary item-prediction head attached
  to early decoder layers, providing a denser learning signal.

The repository also includes reproductions of six continual-learning
baselines (PESO, PISA, LSAT, ICL-TIGER, Replay-Pure-TIGER, SAIL-PIW) and a
suite of analysis tools (gradient-conflict, memory-activation, query
clustering).

---

## 2. Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Prepare data (download → process → train RQ-VAE → emit TIGER index)
bash scripts/setup_data.sh Toys_and_Games cuda:0

# 3. Run a single method
bash run.sh Toys_and_Games baseline_h10 0      # T5 baseline, history=10
bash run.sh Toys_and_Games pkm_routing_aux 0   # full proposed method
bash run.sh Toys_and_Games peso 0              # PESO baseline

# 4. Run all proposed-method variants
bash run.sh Toys_and_Games all 0

# 5. Run all continual-learning baselines
bash run.sh Toys_and_Games all_cl 0
```

Results are written to `log/<dataset>/delta_set_sweep/result.jsonl`,
one JSON line per run with full per-stage / per-user-group metrics.

To export paper-ready tables across datasets and methods:

```bash
python extract_cl_results.py --metric recall@20 --format latex
python extract_cl_results.py --metric ndcg@20  --format tsv
```

---

## 3. Data

### 3.1 Datasets

All experiments use the Amazon Review 2018 corpus
(McAuley Lab, UCSD, public release):

| Dataset           | Time range          | K-core | Approx. items |
|-------------------|---------------------|--------|---------------|
| `Toys_and_Games`  | 2016-10 – 2018-11   | 5      | ~12K          |
| `Video_Games`     | 2012-10 – 2018-11   | 5      | ~17K          |
| `CDs_and_Vinyl`   | 2014-10 – 2018-11   | 5      | ~35K          |
| `Books`           | 2017-10 – 2018-11   | 5      | ~142K         |

Each dataset is sliced chronologically into five equal periods (D0–D4)
for continual evaluation.

### 3.2 Pipeline

`scripts/setup_data.sh` orchestrates the full preparation:

| Step | Script                                  | Purpose                                                   |
|------|-----------------------------------------|-----------------------------------------------------------|
| 1    | `raw_data/download.sh` (wget)           | Download review + metadata JSON                           |
| 2    | `data/0_process.py`                     | Temporal split + K-core=5 filter → D0–D4 CSVs             |
| 3    | `data/1_generate_group.py`              | Stratify test users into 5 activity groups (G0–G4)        |
| 4    | `data/2_generate_user_group_map.py`     | Emit user→group mapping                                   |
| 5    | (HuggingFace cache)                     | Auto-fetch `google-t5/t5-small`                           |
| 6    | `RQ-VAE/generate_embeddings.py`         | Mean-pool T5-encoder item embeddings                      |
| 7    | `RQ-VAE/main.py`                        | Train RQ-VAE → emit TIGER semantic item IDs               |

Replay-Pure-TIGER additionally uses `data/2_generate_Replay-TIGER_data.py`
to construct the replay-buffer variants (D1–D3).

### 3.3 RQ-VAE Configuration

| Hyperparameter   | Default                                  |
|------------------|------------------------------------------|
| `--num_emb_list` | `256 256 256 256`                        |
| `--e_dim`        | 32                                       |
| `--sk_epsilons`  | `0.0 0.0 0.0 0.003`                      |
| `--epochs`       | 5000                                     |
| `--batch_size`   | 480                                      |
| `--lr`           | 1e-3                                     |
| `--layers`       | `2048 1024 512 256 128 64`               |

Output: `data/info/<dataset>.TIGER-index.json`.

---

## 4. Training

- **Backbone**: `google-t5/t5-small` (~60M parameters).
- **Default config**: `configs/train_t5_pkm_warmup.yaml`.

| Hyperparameter          | D0 (scratch) | D1+ (finetune) |
|-------------------------|--------------|----------------|
| Learning rate           | 1e-3         | 1e-3 (`--ft_lr`) |
| Epochs                  | 50           | 50 (`--ft_epochs`) |
| Batch size              | 512          | 512            |
| Optimizer               | AdamW        | AdamW          |
| LR schedule             | Cosine       | Cosine         |
| Warmup ratio            | 0.01         | 0.01           |
| Weight decay            | 1e-3         | 1e-3           |
| Max sequence length     | 512          | 512            |

**Evaluation**: beam search (width 20), test batch size 8, reporting
Recall@{5,10,20} and NDCG@{5,10,20}. Per-group metrics are reported for
the five activity groups G0–G4 (stratified by user activity on D_{t-1}).

---

## 5. Methods

### 5.1 Proposed method and variants

`bash run.sh <dataset> <method> <gpu_id>` dispatches the following:

| Method               | History | PKM                  | Routing            | Aux loss     | Sweep label                |
|----------------------|---------|----------------------|--------------------|--------------|----------------------------|
| `baseline_h2`        | 2       | —                    | —                  | —            | `h2_t5`                    |
| `baseline_h10`       | 10      | —                    | —                  | —            | `h10_t5`                   |
| `pkm`                | 10      | decoder L3           | —                  | —            | `h10_pkm`                  |
| `routing`            | 10      | —                    | early=[3]          | —            | `h10_route_ffn`            |
| `routing_aux`        | 10      | —                    | early=[3]          | 0.1          | `h10_route_ffn_aux`        |
| `pkm_routing_aux`    | 10      | L3 (gated)           | early=[3]          | 0.1          | `h10_route_pkm_gate_aux`   |
| `all`                | —       | —                    | —                  | —            | (runs all of the above)    |

#### Component knobs

**PKM** (`pkm.t5_seq2seq.*`):
```yaml
pk_is_enabled: true
pk_decoder_layers: [3]    # layers replaced by HashingMemory
pk_mem_n_keys: 128        # keys per head
pk_mem_heads: 4
pk_mem_knn: 32            # top-k per half-key lookup
pk_topk: 8                # final top-k
pk_mem_k_dim: 512
pk_mem_gated: false       # set true in the full combo
pk_warmup_epochs: 10      # freeze PKM then train backbone first
```

**Cross-attention routing** (`routing.*`):
```yaml
enabled: true
early_layers: [3]         # layers that see full history
recent_history_len: 2     # other layers attend last-N items
gate_l1_weight: 0.0       # >0 enables gated variant
```

**Auxiliary loss** (`routing.aux_loss_weight`): any positive weight
activates an item-prediction head at `early_layers`; works independently
of `routing.enabled`.

### 5.2 Continual-learning baselines

| Method                | Sweep label  | Description                                            |
|-----------------------|--------------|--------------------------------------------------------|
| `pure`                | `pure`       | Pure-TIGER continual finetune                          |
| `icl`                 | `icl`        | In-context learning over recent items                  |
| `replay`              | `replay`     | Replay buffer of past-period items                     |
| `lsat`                | `lsat`       | LSAT-style task adapters                               |
| `sail`                | `sail`       | SAIL with personalised imitation weights (PIW)        |
| `pisa`                | `pisa`       | PISA continual adaptation                              |
| `peso`                | `peso`       | PESO (single LoRA + KL regularisation, full-FT mode)   |

Configurations live in `configs/best_*.yaml` and `configs/good_*.yaml`.
Use `bash run.sh <dataset> all_cl <gpu>` to run every baseline.

### 5.3 Ablations

All ablations in the paper are reproducible through the sweep runner:

```bash
# Recent-history sweep (recent ∈ {2,4,6,8} × {ffn_aux, pkm_aux})
python docs/run_delta_set_sweep.py --labels recent_sweep_*

# Memory-vocab and topK sweep
python docs/run_delta_set_sweep.py --labels nk_topk_*

# λ (auxiliary loss weight) sweep
python docs/run_delta_set_sweep.py --labels lambda_*

# Memory-layer placement sweep
python docs/run_delta_set_sweep.py --labels memlayer_*

# Full-history vs. -aux ablation
python docs/run_delta_set_sweep.py --labels p0_ablation_*
```

### 5.4 Multi-GPU sweep

```bash
for w in 0 1 2 3; do
  CUDA_VISIBLE_DEVICES=$w python docs/run_delta_set_sweep.py \
    --dataset Toys_and_Games \
    --time_range 2016-10-2018-11 \
    --num_workers 4 --worker_id $w &
done
wait
```

---

## 6. Continual-Learning Protocol

Every method is evaluated under the same chain:

```
D0  train (from scratch) → eval on D1 (per group G0–G4)
D1  finetune (from D0)   → eval on D2
D2  finetune (from D1)   → eval on D3
D3  finetune (from D2)   → eval on D4
```

`extract_cl_results.py` aggregates the four-stage chain into a single
average per (dataset, method) and emits the result in `table` / `latex` /
`tsv` formats for direct inclusion in the paper.

---

## 7. Analysis Tools

To reproduce the analyses on retained D0–D3 checkpoints
(`p3_keep_ckpts`):

| Script                                     | Output                                                        |
|--------------------------------------------|---------------------------------------------------------------|
| `analysis/delta_set_analysis.py`           | Per-sample gradient conflict, group cosine similarity (D1–D3) |
| `docs/export_tb_images_from_events.py`     | Export TensorBoard PNG figures from event files               |
| `plot_test_results.py`                     | Plot per-stage metric trajectories                            |
| `docs/write_result_jsonl.py`               | Re-emit `result.jsonl` from per-group test logs               |

Memory-activation heatmaps and UMAP query clusters are produced by the
hooks in `pkm/monitor.py` (set `pkm.monitor.enabled: true` in the config).

---

## 8. Repository Layout

```
.
├── run.sh                              # unified experiment launcher
├── extract_cl_results.py               # paper-ready result extractor (table/latex/tsv)
├── train.py                            # training entry point
├── test.py                             # evaluation entry point
├── data.py / collator.py / utils.py    # dataset + data-loading utilities
├── evaluate.py / generation_trie.py    # ranking metric + constrained decoding
│
├── configs/                            # YAML configs for all methods
│   ├── train_t5_pkm_warmup.yaml        # default proposed-method config
│   ├── best_{icl,pure,replay_pure}.yaml
│   └── good_{lsat,peso,pisa,sail_piw}.yaml
│
├── models/
│   ├── routed_t5.py                    # cross-attention routing + aux head
│   └── decoder_only/                   # alternative decoder-only backbone
├── modules/
│   ├── continual_lora.py               # continual LoRA (PESO/PISA backbone)
│   ├── lsat_ta.py                      # LSAT task adapters
│   ├── piw.py                          # personalised imitation weights (SAIL)
│   ├── embedding.py / transformer.py   # shared building blocks
│   └── normalize.py
├── pkm/
│   ├── memory.py                       # Product-Key Memory module
│   ├── context.py                      # global PKM context (warmup / hooks)
│   ├── monitor.py                      # activation logging + clustering hooks
│   └── config.py
│
├── RQ-VAE/                             # TIGER semantic-ID tokeniser
│   ├── main.py / trainer.py
│   ├── generate_embeddings.py / generate_indices_sk.py
│   └── models/, modules/
│
├── data/                               # preprocessing pipeline
│   ├── 0_process.py                    # temporal split + K-core
│   ├── 1_generate_group.py             # test-user activity grouping
│   ├── 2_generate_user_group_map.py
│   ├── 2_generate_Replay-TIGER_data.py # replay-buffer dataset
│   ├── generate_block_json.py
│   └── generate_item_embeddings.py
├── raw_data/download.sh                # Amazon Review 2018 download
│
├── scripts/                            # one-shot setup scripts
│   └── setup_data.sh / setup_data_no_rqvae.sh / setup_data_nodownload.sh
│
├── docs/                               # sweep drivers + reporting
│   ├── run_delta_set_sweep.py          # CL sweep runner (used by run.sh)
│   ├── run_t5_pkm_sweep.py / run_t5_pkm_warmup_sweep.py
│   ├── dataset_stats.py / dataset_stats_v2.py
│   ├── export_tb_images_from_events.py
│   ├── write_result_jsonl.py
│   └── *.yaml                          # sweep specifications
│
├── analysis/
│   └── delta_set_analysis.py           # gradient-conflict analysis
│
├── slurm/                              # cluster launch templates
└── requirements.txt
```

---

## 9. Reproducibility Notes

- All randomness is seeded via `utils.set_seed`. The same seed is used
  across the four-stage CL chain so that data-loader shuffling is
  comparable across methods.
- HuggingFace Trainer always writes a `checkpoint-{max_steps}` file at
  the end of each stage; downstream stages load from it automatically.
- For exact-match reproduction of the paper tables, run
  `python extract_cl_results.py --metric recall@20 --format latex` on a
  fully-populated `log/<dataset>/delta_set_sweep/result.jsonl`.

---

## 10. License & Acknowledgements

Code is released under the [MIT License](LICENSE). The TIGER tokeniser
is adapted from the original public TIGER implementation; the Amazon
Review 2018 dataset is © UCSD McAuley Lab and used under its
public-release terms. All other implementations (continual LoRA,
PISA/PESO/LSAT/SAIL-PIW reproductions, Product-Key Memory integration,
routing, auxiliary head) are authored by the authors of this work.
