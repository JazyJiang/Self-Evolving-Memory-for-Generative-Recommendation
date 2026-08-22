import json
import logging
import os
import random
import datetime

import numpy as np
import torch
from torch.utils.data import ConcatDataset
from data import SeqRecDataset, SeqRecDatasetCSV
import math

def parse_global_args(parser):


    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--base_model", type=str, default="/media/zhengbowen/ckpt/tiger/",help="basic model path")

    parser.add_argument("--output_dir", type=str,
                        default="/media/zhengbowen/ckpt/tiger/",
                        help="The output directory")
    parser.add_argument("--special_token_for_answer", default=None, help="activate for Qwen backbone")
    parser.add_argument("--train_file", type=str)
    parser.add_argument("--valid_file", type=str)
    parser.add_argument("--test_file", type=str)
    parser.add_argument(
        "--continual_method",
        type=str,
        default="pure",
        choices=["pure", "icl", "replay", "lsat", "sail_piw", "pisa", "peso"],
        help="Continual learning method switch.",
    )
    parser.add_argument(
        "--main_metric",
        type=str,
        default="ndcg@10",
        help="Primary metric for model selection/reporting.",
    )
    return parser

def parse_dataset_args(parser):
    parser.add_argument("--data_path", type=str, default="/media/zhengbowen/data/Amazon2018/Processed/",
                        help="data directory")
    parser.add_argument("--tasks", type=str, default="seqrec",
                        help="Downstream tasks, separate by comma")
    parser.add_argument("--dataset", type=str, default="Games", help="Dataset name")
    parser.add_argument("--index_file", type=str, default=".llamaindex-sk4-sk.json", help="the item indices file")

    # arguments related to sequential task
    parser.add_argument("--max_his_len", type=int, default=10,
                        help="the max number of items in history sequence, -1 means no limit")
    parser.add_argument("--add_prefix", action="store_true", default=False,
                        help="whether add sequential prefix in history")
    parser.add_argument("--his_sep", type=str, default=", ", help="The separator used for history")
    parser.add_argument("--only_train_response", action="store_true", default=False,
                        help="whether only train on responses")

    parser.add_argument("--train_prompt_sample_num", type=str, default="1",
                        help="the number of sampling prompts for each task")
    parser.add_argument("--train_data_sample_num", type=str, default="-1",
                        help="the number of sampling prompts for each task")

    # ICL arguments
    parser.add_argument("--use_icl", action="store_true", default=False,
                        help="whether use in-context learning")
    parser.add_argument("--num_icl_examples", type=int, default=4,
                        help="number of ICL examples")
    
    # Negative Sampling arguments
    parser.add_argument("--num_negatives", type=int, default=1,
                        help="number of negative samples for contrastive learning")
    parser.add_argument("--rating_threshold", type=float, default=3.0,
                        help="threshold for defining negative samples from ratings")
    parser.add_argument("--user_col", type=str, default="user_id",
                        help="column name used as stable user id key")

    # arguments related for evaluation
    parser.add_argument("--valid_prompt_id", type=int, default=0,
                        help="The prompt used for validation")
    parser.add_argument("--sample_valid", action="store_true", default=True,
                        help="use sampled prompt for validation")
    parser.add_argument("--valid_prompt_sample_num", type=int, default=2,
                        help="the number of sampling validation sequential recommendation prompts")

    return parser

def parse_train_args(parser):

    parser.add_argument("--optim", type=str, default="adamw_torch", help='The name of the optimizer')
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--per_device_batch_size", type=int, default=8)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=2)
    parser.add_argument("--logging_step", type=int, default=10)
    parser.add_argument("--model_max_length", type=int, default=1024)
    parser.add_argument("--weight_decay", type=float, default=0.01)

    parser.add_argument("--resume_from_checkpoint", type=str, default=None, help="either training checkpoint or final adapter")

    parser.add_argument("--warmup_ratio", type=float, default=0.01)
    parser.add_argument("--lr_scheduler_type", type=str, default="cosine")
    parser.add_argument("--save_and_eval_strategy", type=str, default="epoch")
    parser.add_argument("--save_and_eval_steps", type=int, default=1000)
    parser.add_argument("--fp16",  action="store_true", default=False)
    parser.add_argument("--bf16", action="store_true", default=False)
    parser.add_argument("--deepspeed", type=str, default="./config/ds_z3_bf16.json")
    parser.add_argument("--dataloader_num_workers", type=int, default=8,
                        help="Number of dataloader workers for training/eval")

    # Early stopping (optional, for Pure/Replay hyper-search; default off for backward compatibility)
    parser.add_argument("--use_early_stopping", action="store_true", default=False,
                        help="Enable EarlyStoppingCallback based on eval_loss")
    # Conservative defaults shared by Pure/Replay:
    # - min epochs before early-stop check: avoid stopping too early on noisy curves
    # - patience=8: require longer no-improve streak before stopping
    parser.add_argument("--early_stopping_patience", type=int, default=8,
                        help="Patience for early stopping (epochs without improvement)")
    parser.add_argument("--early_stopping_threshold", type=float, default=1e-4,
                        help="Minimum improvement threshold for early stopping")
    parser.add_argument("--early_stopping_min_epochs", type=int, default=10,
                        help="Minimum epochs to run before enabling early stopping checks")
    # LSAT
    parser.add_argument("--lsat_long_window_mode", type=str, default="rolling_expand",
                        choices=["rolling_expand"], help="LSAT long branch data windowing mode")
    parser.add_argument("--lsat_merge_mode", type=str, default="en",
                        choices=["en", "ta"], help="LSAT inference merge mode")
    parser.add_argument("--lsat_alpha_grid", type=str, default="0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0",
                        help="LSAT alpha/lambda search grid")
    parser.add_argument("--lsat_branch", type=str, default="short",
                        choices=["long", "short"], help="Branch to train in LSAT mode")
    # SAIL-PIW
    parser.add_argument("--piw_feature_source", type=str, default="encoder_cluster_shift",
                        choices=["encoder_cluster_shift"], help="PIW feature source")
    parser.add_argument("--piw_weight_file", type=str, default=None,
                        help="Optional path to precomputed PIW weights")
    parser.add_argument("--piw_num_clusters", type=int, default=20)
    parser.add_argument("--piw_weight_clip_min", type=float, default=0.05)
    parser.add_argument("--piw_weight_clip_max", type=float, default=0.95)
    parser.add_argument("--sail_stability_lambda", type=float, default=1.0)
    # PISA
    parser.add_argument("--pisa_ratio", type=float, default=0.2)
    parser.add_argument("--pisa_alpha", type=float, default=1.0)
    parser.add_argument("--pisa_beta", type=float, default=1.0)
    parser.add_argument("--pisa_enable_forward", action="store_true", default=False)
    parser.add_argument("--pisa_enable_neighbor", action="store_true", default=False)
    parser.add_argument("--teacher_prev_path", type=str, default=None)
    parser.add_argument("--teacher_fwd_path", type=str, default=None)
    parser.add_argument("--stage_id", type=int, default=0)

    # PESO continual LoRA
    parser.add_argument("--lora_r", type=int, default=8,
                        help="LoRA rank for PESO continual adapters")
    parser.add_argument("--lora_alpha", type=int, default=16,
                        help="LoRA alpha scaling factor")
    parser.add_argument("--lora_dropout", type=float, default=0.05,
                        help="LoRA dropout rate")
    parser.add_argument("--num_blocks", type=int, default=5,
                        help="Number of data blocks for PESO continual learning")
    parser.add_argument("--continual_loss_weight", type=float, default=1.0,
                        help="Weight for PESO continual regularization loss")
    parser.add_argument("--peso_option", type=str, default="kldiv_latest",
                        choices=["kldiv_latest", "kldiv", "l2", "orthogonal",
                                 "kldiv_noinherit"],
                        help="PESO regularization variant")

    return parser

def parse_test_args(parser):
    parser.add_argument("--ckpt_path", type=str,
                        default="/media/zhengbowen/ckpt/tiger/",
                        help="The checkpoint path")
    parser.add_argument("--filter_items", action="store_true", default=False,
                        help="whether filter illegal items")

    parser.add_argument("--results_file", type=str,
                        default="./results/test-ddp.json",
                        help="result output path")

    parser.add_argument("--test_batch_size", type=int, default=2)
    parser.add_argument("--num_beams", type=int, default=20)
    parser.add_argument("--max_new_tokens", type=int, default=128,
                        help="max number of new tokens to generate")
    parser.add_argument("--sample_num", type=int, default=-1,
                        help="test sample number, -1 represents using all test data")
    parser.add_argument("--gpu_id", type=int, default=0,
                        help="GPU ID when testing with single GPU")
    parser.add_argument("--test_prompt_ids", type=str, default="0",
                        help="test prompt ids, separate by comma. 'all' represents using all")
    parser.add_argument("--metrics", type=str, default="hit@1,hit@5,hit@10,ndcg@5,ndcg@10",
                        help="test metrics, separate by comma")
    parser.add_argument("--test_task", type=str, default="SeqRec")
    parser.add_argument(
        "--model_type",
        type=str,
        default="t5",
        choices=["t5", "decoder_only"],
        help="which model family to use at test time",
    )
    parser.add_argument(
        "--tokenizer_path",
        type=str,
        default="",
        help="optional tokenizer path; empty means try ckpt_path then base_model",
    )
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=10,
        help="max tokens to generate for the predicted item",
    )
    return parser

    # ICL arguments
    if not any(action.dest == "use_icl" for action in parser._actions):
        parser.add_argument("--use_icl", action="store_true", default=False,
                            help="whether use in-context learning")
    if not any(action.dest == "num_icl_examples" for action in parser._actions):
        parser.add_argument("--num_icl_examples", type=int, default=0,
                            help="number of ICL examples")
    if not any(action.dest == "model_max_length" for action in parser._actions):
        parser.add_argument("--model_max_length", type=int, default=1024)
    parser.add_argument("--lsat_ckpt_long", type=str, default=None)
    parser.add_argument("--lsat_ckpt_short", type=str, default=None)
    parser.add_argument("--lsat_alpha", type=float, default=0.5)
    parser.add_argument("--lsat_merge_mode", type=str, default="en", choices=["en", "ta"])

def parse_decoder_only_args(parser):
    parser.add_argument("--d_model", type=int, default=512)
    parser.add_argument("--n_layers", type=int, default=6)
    parser.add_argument("--n_heads", type=int, default=8)
    parser.add_argument("--head_dim", type=int, default=None)
    parser.add_argument("--n_kv_heads", type=int, default=None)

    parser.add_argument("--multiple_of", type=int, default=256)
    parser.add_argument("--ffn_dim_multiplier", type=float, default=None)

    parser.add_argument("--ffn_dim", type=int, default=2048)  # backward-compat
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--rope_theta", type=float, default=10000.0)
    parser.add_argument("--max_seq_len", type=int, default=2048)

    parser.add_argument("--init_base_std", type=float, default=None)
    parser.add_argument(
        "--init_std_factor",
        type=str,
        default="disabled",
        choices=["disabled", "global_depth", "current_depth", "dim_ratio"],
    )

    parser.add_argument("--pk_is_enabled", action="store_true", default=False)
    parser.add_argument("--pk_layers", type=str, default="")
    parser.add_argument("--pk_mem_n_keys", type=int, default=128)
    parser.add_argument("--pk_mem_heads", type=int, default=4)
    parser.add_argument("--pk_mem_knn", type=int, default=None)

    parser.add_argument("--pk_mem_share_values", action="store_true", default=True)
    parser.add_argument("--pk_mem_k_dim", type=int, default=512)
    parser.add_argument("--pk_mem_v_dim", type=int, default=-1)
    parser.add_argument("--pk_swilu_projection", action="store_true", default=True)
    parser.add_argument("--pk_value_fixed_lr", type=float, default=0.001)
    parser.add_argument("--pk_value_weight_decay", type=float, default=0.0)
    parser.add_argument("--pk_mem_gated", action="store_true", default=False)
    parser.add_argument("--pk_peer_variant", action="store_true", default=False)

    parser.add_argument("--pk_topk", type=int, default=8)      # backward-compat
    parser.add_argument("--pk_mem_dim", type=int, default=256) # backward-compat
    parser.add_argument("--pk_use_gating", action="store_true", default=False)  # backward-compat
    return parser


def get_local_time():
    cur = datetime.datetime.now()
    cur = cur.strftime("%b-%d-%Y_%H-%M-%S")

    return cur


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # 默认性能模式（TRAIN_SPEED_MODE=1）：启用 cudnn + benchmark，关闭确定性约束
    # 若需要严格复现，可设置 TRAIN_SPEED_MODE=0
    speed_mode = os.environ.get("TRAIN_SPEED_MODE", "1") == "1"
    torch.backends.cudnn.enabled = True
    if speed_mode:
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        if hasattr(torch.backends, "cuda") and hasattr(torch.backends.cuda, "matmul"):
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
    else:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

def ensure_dir(dir_path):

    os.makedirs(dir_path, exist_ok=True)


def _to_str_list(v):
    if v is None:
        return []
    if isinstance(v, (list, tuple)):
        return [str(x) for x in v]
    s = str(v).strip()
    if s == "":
        return []
    return [x.strip() for x in s.split(",") if x.strip()]


def _to_int_list(v):
    if v is None:
        return []
    if isinstance(v, (list, tuple)):
        return [int(x) for x in v]
    s = str(v).strip()
    if s == "":
        return []
    return [int(x) for x in s.split(",") if x.strip()]


def load_datasets(cfg):
    tasks = _to_str_list(cfg.dataset.tasks)

    train_prompt_sample_num = _to_int_list(cfg.dataset.train_prompt_sample_num)
    assert len(tasks) == len(train_prompt_sample_num), "prompt sample number does not match task number"
    train_data_sample_num = _to_int_list(cfg.dataset.train_data_sample_num)
    assert len(tasks) == len(train_data_sample_num), "data sample number does not match task number"

    train_datasets = []
    for task, prompt_sample_num, data_sample_num in zip(tasks, train_prompt_sample_num, train_data_sample_num):
        if task.lower() == "seqrec":
            dataset = SeqRecDatasetCSV(cfg, mode="train", sample_num=data_sample_num)
        else:
            raise NotImplementedError
        train_datasets.append(dataset)

    train_data = ConcatDataset(train_datasets)

    # FIX: valid_data must be a Dataset instance, not a class
    valid_data = SeqRecDatasetCSV(cfg, mode="valid", sample_num=-1)

    return train_data, valid_data

def load_test_dataset(cfg):
    task = str(cfg.test.task).lower()
    sample_num = int(cfg.test.sample_num)

    if task == "seqrec":
        test_data = SeqRecDatasetCSV(cfg, mode="test", sample_num=sample_num)
    else:
        raise NotImplementedError(f"Unsupported test.task: {cfg.test.task}")

    return test_data

def prefix_allowed_tokens_fn(candidate_trie):
    def prefix_allowed_tokens(batch_id, sentence):
        sentence = sentence.tolist()
        trie_out = candidate_trie.get(sentence)
        return trie_out

    return prefix_allowed_tokens

def load_json(file):
    with open(file, 'r') as f:
        data = json.load(f)
    return data



def computeTopNAccuracy(GroundTruth, predictedIndices, topN, rank=None):
    precision = [] 
    recall = [] 
    NDCG = [] 
    MRR = []
    
    for index in range(len(topN)):
        sumForPrecision = 0
        sumForRecall = 0
        sumForNdcg = 0
        sumForMRR = 0
        user_length = 0
        cnt = 0
        for i in range(len(predictedIndices)):  # for a user,
            if len(GroundTruth[i]) != 0:
                # if (rank is not None) and (rank==0):
                #     ipdb.set_trace()
                user_length += 1
                mrrFlag = True
                userHit = 0
                userMRR = 0
                dcg = 0
                idcg = 0
                idcgCount = len(GroundTruth[i])
                ndcg = 0
                hit = []
                for j in range(topN[index]):
                    if predictedIndices[i][j] in GroundTruth[i]:
                        if (rank is not None) and (rank==0):
                            print("correct one!!")
                            # ipdb.set_trace()
                        # if Hit!
                        dcg += 1.0/math.log2(j + 2)
                        if mrrFlag:
                            userMRR = (1.0/(j+1.0))
                            mrrFlag = False
                        userHit += 1
                
                    if idcgCount > 0:
                        idcg += 1.0/math.log2(j + 2)
                        idcgCount = idcgCount-1
                            
                if(idcg != 0):
                    ndcg += (dcg/idcg)
                    
                sumForPrecision += userHit / topN[index]
                sumForRecall += userHit / len(GroundTruth[i])               
                sumForNdcg += ndcg
                sumForMRR += userMRR
        
        # print(f"{cnt} samples retrieve less than top {topN[index]} samples.")
        precision.append(round(sumForPrecision / user_length, 4))
        recall.append(round(sumForRecall / user_length, 4))
        NDCG.append(round(sumForNdcg / user_length, 4))
        MRR.append(round(sumForMRR / user_length, 4))
        
    return precision, recall, NDCG, MRR


def print_results(loss, valid_result, test_result):
    """output the evaluation results."""
    if loss is not None:
        print("[Train]: loss: {:.4f}".format(loss))
    if valid_result is not None: 
        print("[Valid]: Precision: {} Recall: {} NDCG: {} MRR: {}".format(

                            '-'.join([str(x) for x in valid_result[0]]), 
                            '-'.join([str(x) for x in valid_result[1]]), 
                            '-'.join([str(x) for x in valid_result[2]]), 
                            '-'.join([str(x) for x in valid_result[3]])))
    if test_result is not None: 
        print("[Test]: Precision: {} Recall: {} NDCG: {} MRR: {}".format(
                            '-'.join([str(x) for x in test_result[0]]), 
                            '-'.join([str(x) for x in test_result[1]]), 
                            '-'.join([str(x) for x in test_result[2]]), 
                            '-'.join([str(x) for x in test_result[3]])))