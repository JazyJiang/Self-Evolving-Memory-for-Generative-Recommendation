import argparse
import copy
import glob
import json
import inspect
import os
import shutil
import sys
import warnings
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from omegaconf import OmegaConf
from transformers import T5Config, T5ForConditionalGeneration, T5Tokenizer
from transformers.integrations import TensorBoardCallback
from torch.utils.tensorboard import SummaryWriter

from collator import Collator
from models.decoder_only import DecoderOnlyConfig, DecoderOnlyForCausalLM
from models.routed_t5 import enable_cross_attention_routing, enable_aux_prediction_head
from modules.continual_lora import (
    ContinualLoRALinear, apply_continual_lora,
    set_current_block, save_current_matrices, print_trainable_parameters,
    merge_and_unwrap,
    DualContinualLoRALinear, apply_dual_lora,
    set_dual_current_block, save_dual_current_matrices,
    merge_dual_and_unwrap, print_dual_trainable_parameters,
)
from modules.piw import PersonalizedImitationWeights
from pkm.memory import HashingMemory
from pkm.context import PKMContext
from pkm.monitor import PKMMonitor
from utils import ensure_dir, load_datasets, set_seed


def _parse_config_and_overrides(argv: List[str]) -> Tuple[Optional[str], List[str]]:
    config_path: Optional[str] = None
    dotlist: List[str] = []

    i = 0
    while i < len(argv):
        a = argv[i]

        if a in {"-h", "--help"}:
            print(
                "Usage examples:\n"
                "  torchrun ... train.py config=path.yaml train.output_dir=./ckpt\n"
                "  torchrun ... train.py --config path.yaml model.decoder_only.d_model=512\n"
                "\n"
                "Supported forms:\n"
                "  config=path.yaml / --config path.yaml / --config=path.yaml\n"
                "  key=value (OmegaConf dotlist; supports nested keys like train.output_dir)\n"
            )
            raise SystemExit(0)

        if a.startswith("config="):
            config_path = a.split("=", 1)[1].strip()
            i += 1
            continue
        if a == "--config":
            if i + 1 >= len(argv):
                raise ValueError("--config requires a value")
            config_path = argv[i + 1].strip()
            i += 2
            continue
        if a.startswith("--config="):
            config_path = a.split("=", 1)[1].strip()
            i += 1
            continue

        if "=" in a:
            k, v = a.split("=", 1)
            k = k.strip()
            if k == "config":
                config_path = v.strip()
            else:
                if k.startswith("+"):
                    k = k[1:]
                dotlist.append(f"{k}={v.strip()}")
            i += 1
            continue

        raise ValueError(
            f"Unrecognized argument: {a}. "
            "Legacy flags like '--output_dir xxx' are not supported. "
            "Use 'train.output_dir=xxx' style dotlist overrides."
        )

    return config_path, dotlist


# =========================================================================
#  CL helper functions
# =========================================================================

def ensure_model_in_output_root(output_dir: str) -> None:
    root_model = os.path.join(output_dir, "model.safetensors")
    root_bin = os.path.join(output_dir, "pytorch_model.bin")
    if os.path.isfile(root_model) or os.path.isfile(root_bin):
        return
    pattern = os.path.join(output_dir, "checkpoint-*")
    subdirs = glob.glob(pattern)
    if not subdirs:
        return
    def _sort_key(p):
        base = os.path.basename(p)
        if base.startswith("checkpoint-"):
            try:
                return int(base.split("-")[1])
            except (IndexError, ValueError):
                return 0
        return 0
    latest = max(subdirs, key=_sort_key)
    model_src = os.path.join(latest, "model.safetensors")
    bin_src = os.path.join(latest, "pytorch_model.bin")
    for src, name in [(model_src, "model.safetensors"), (bin_src, "pytorch_model.bin")]:
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(output_dir, name))
            return
    idx_src = os.path.join(latest, "model.safetensors.index.json")
    if os.path.isfile(idx_src):
        shutil.copy2(idx_src, os.path.join(output_dir, "model.safetensors.index.json"))
        for f in glob.glob(os.path.join(latest, "model.safetensors.*")):
            if os.path.isfile(f):
                shutil.copy2(f, os.path.join(output_dir, os.path.basename(f)))


def _build_default_piw_weight_file(cfg) -> Optional[str]:
    train_file = str(cfg.dataset.get("train_file", "") or "")
    if not train_file or not os.path.isfile(train_file):
        return None
    user_col = str(cfg.dataset.get("user_col", "user_id"))
    df = pd.read_csv(train_file)
    if user_col not in df.columns:
        return None
    drift = {}
    for uid, sdf in df.groupby(user_col):
        lengths = []
        for _, row in sdf.iterrows():
            try:
                hist = eval(row["history_item_id"])
                lengths.append(len(hist))
            except Exception:
                continue
        if lengths:
            key = int(uid) if str(uid).isdigit() else abs(hash(str(uid))) % (10 ** 9)
            drift[key] = float(np.std(lengths))
    cl_cfg = cfg.get("continual", {})
    piw = PersonalizedImitationWeights(
        clip_min=float(cl_cfg.get("piw_weight_clip_min", 0.05)),
        clip_max=float(cl_cfg.get("piw_weight_clip_max", 0.95)),
    )
    piw.fit_from_drift(drift)
    analysis_dir = os.path.join(str(cfg.train.output_dir), "analysis")
    ensure_dir(analysis_dir)
    stage_id = int(cl_cfg.get("stage_id", 0))
    out_file = os.path.join(analysis_dir, f"piw_weights_stage{stage_id}.json")
    piw.save(out_file)
    return out_file


def _route_continual_method(cfg):
    cl_cfg = cfg.get("continual", {})
    method = str(cl_cfg.get("method", "pure"))
    supported = {"pure", "icl", "replay", "lsat", "sail_piw", "pisa", "peso"}
    if method not in supported:
        raise ValueError(f"Unsupported continual_method={method}")
    if method in {"pure", "icl", "replay"}:
        noisy_keys = ["teacher_prev_path", "teacher_fwd_path", "piw_weight_file"]
        for k in noisy_keys:
            if cl_cfg.get(k, None):
                warnings.warn(f"{k} is ignored when continual_method={method}", RuntimeWarning)
    stage_id = int(cl_cfg.get("stage_id", 0))
    output_dir = str(cfg.train.output_dir)
    if method == "lsat":
        branch = cl_cfg.get("lsat_branch", "short")
        cfg.train.output_dir = os.path.join(output_dir, "continual", f"lsat_{branch}", f"stage{stage_id}")
    elif method == "sail_piw":
        cfg.train.output_dir = os.path.join(output_dir, "continual", "sail_piw", f"stage{stage_id}")
        if not cl_cfg.get("piw_weight_file"):
            piw_file = _build_default_piw_weight_file(cfg)
            if piw_file:
                OmegaConf.update(cfg, "continual.piw_weight_file", piw_file)
    elif method == "pisa":
        cfg.train.output_dir = os.path.join(output_dir, "continual", "pisa", f"stage{stage_id}")
        if not cl_cfg.get("piw_weight_file"):
            piw_file = _build_default_piw_weight_file(cfg)
            if piw_file:
                OmegaConf.update(cfg, "continual.piw_weight_file", piw_file)
    elif method == "peso":
        cfg.train.output_dir = os.path.join(output_dir, "continual", "peso", f"stage{stage_id}")
    return cfg


# =========================================================================
#  CL Trainer & callbacks
# =========================================================================

class ContrastiveTrainer(transformers.Trainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.teacher_prev = None
        self.teacher_fwd = None
        self._branch_log_emitted = False
        self.piw = PersonalizedImitationWeights(
            clip_min=getattr(self.args, "piw_weight_clip_min", 0.05),
            clip_max=getattr(self.args, "piw_weight_clip_max", 0.95),
        )
        self._load_teachers_and_weights()

    def _load_teachers_and_weights(self):
        method = getattr(self.args, "continual_method", "pure")
        stage_id = int(getattr(self.args, "stage_id", 0))
        teacher_prev_path = getattr(self.args, "teacher_prev_path", None)
        teacher_fwd_path = getattr(self.args, "teacher_fwd_path", None)
        piw_weight_file = getattr(self.args, "piw_weight_file", None)
        if teacher_prev_path:
            self.teacher_prev = T5ForConditionalGeneration.from_pretrained(
                teacher_prev_path, low_cpu_mem_usage=True, ignore_mismatched_sizes=True
            ).to(self.args.device)
            self.teacher_prev.eval()
        if teacher_fwd_path:
            self.teacher_fwd = T5ForConditionalGeneration.from_pretrained(
                teacher_fwd_path, low_cpu_mem_usage=True, ignore_mismatched_sizes=True
            ).to(self.args.device)
            self.teacher_fwd.eval()
        if piw_weight_file and os.path.isfile(piw_weight_file):
            self.piw.load(piw_weight_file)
        if method == "sail_piw" and stage_id > 0 and self.teacher_prev is None:
            raise RuntimeError(
                f"SAIL-PIW requires teacher_prev_path at stage {stage_id}, "
                f"but got: {teacher_prev_path}"
            )
        if method == "pisa":
            if stage_id > 0 and self.teacher_prev is None:
                raise RuntimeError(
                    f"PISA requires teacher_prev_path at stage {stage_id}, "
                    f"but got: {teacher_prev_path}"
                )
            if self.teacher_fwd is None:
                raise RuntimeError(
                    "PISA step-B requires teacher_fwd_path, but it is missing/unloadable."
                )

    @staticmethod
    def _kl_loss(student_logits, teacher_logits, temperature=1.0):
        s_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
        t_probs = F.softmax(teacher_logits / temperature, dim=-1)
        return F.kl_div(s_log_probs, t_probs, reduction="batchmean") * (temperature ** 2)

    def _compute_distill(self, model_inputs, student_outputs, teacher_model):
        if teacher_model is None:
            return student_outputs.loss.new_tensor(0.0)
        with torch.no_grad():
            t_out = teacher_model(
                input_ids=model_inputs["input_ids"],
                attention_mask=model_inputs["attention_mask"],
                labels=model_inputs["labels"],
            )
        return self._kl_loss(student_outputs.logits, t_out.logits)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        user_ids = inputs.pop("user_id", None)
        inputs.pop("group_ids", None)  # CL methods don't use group_ids
        outputs = model(**inputs)
        gen_loss = outputs.loss

        total_loss = gen_loss
        method = getattr(self.args, "continual_method", "pure")
        if not self._branch_log_emitted:
            print(
                f"[ASSERT] continual branch active: method={method}, "
                f"stage={getattr(self.args, 'stage_id', 'NA')}, "
                f"teacher_prev_loaded={self.teacher_prev is not None}, "
                f"teacher_fwd_loaded={self.teacher_fwd is not None}"
            )
            self._branch_log_emitted = True
        if user_ids is not None and method in {"sail_piw", "pisa"}:
            w_np = self.piw.get(user_ids.detach().cpu().numpy().tolist())
            w = torch.from_numpy(w_np).to(gen_loss.device)
            w_mean = w.mean()
            stab_loss = self._compute_distill(inputs, outputs, self.teacher_prev)
            if method == "sail_piw":
                lam = getattr(self.args, "sail_stability_lambda", 1.0)
                total_loss = gen_loss + lam * (1.0 - w_mean) * stab_loss
            else:
                plastic_loss = self._compute_distill(inputs, outputs, self.teacher_fwd)
                ratio = float(getattr(self.args, "pisa_ratio", 0.2))
                if ratio > 0:
                    q_low = torch.quantile(w, ratio)
                    q_high = torch.quantile(w, 1.0 - ratio)
                    top_mask = (w >= q_high).float()
                    bottom_mask = (w <= q_low).float()
                    if top_mask.sum() > 0:
                        plastic_loss = plastic_loss * (1.0 + 0.2 * top_mask.mean())
                    if bottom_mask.sum() > 0:
                        stab_loss = stab_loss * (1.0 + 0.2 * bottom_mask.mean())
                alpha = getattr(self.args, "pisa_alpha", 1.0)
                beta = getattr(self.args, "pisa_beta", 1.0)
                total_loss = gen_loss + alpha * w_mean * plastic_loss + beta * (1.0 - w_mean) * stab_loss

        return (total_loss, outputs) if return_outputs else total_loss


class MinEpochEarlyStoppingCallback(transformers.EarlyStoppingCallback):
    def __init__(self, early_stopping_patience=8, early_stopping_threshold=1e-4, min_epochs=10):
        super().__init__(early_stopping_patience=early_stopping_patience,
                         early_stopping_threshold=early_stopping_threshold)
        self.min_epochs = min_epochs

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        cur_epoch = state.epoch if state.epoch is not None else 0.0
        if cur_epoch < self.min_epochs:
            return control
        return super().on_evaluate(args, state, control, metrics=metrics, **kwargs)


class ContinualLoRATrainer(transformers.Trainer):
    """Trainer that accumulates PESO continual regularization loss from LoRA modules."""

    def __init__(self, *args, continual_loss_weight=0.1, **kwargs):
        super().__init__(*args, **kwargs)
        self.continual_loss_weight = continual_loss_weight

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        outputs = model(**inputs)
        loss = outputs.loss

        if self.continual_loss_weight > 0:
            cl_total = torch.tensor(0.0, device=loss.device)
            cnt = 0
            for _, module in model.named_modules():
                if isinstance(module, ContinualLoRALinear):
                    cl_loss, _ = module.compute_continual_loss()
                    cl_total = cl_total + cl_loss
                    cnt += 1
            if cnt > 0:
                loss = loss + self.continual_loss_weight * (cl_total / cnt)

        return (loss, outputs) if return_outputs else loss


class LSATLoRATrainer(transformers.Trainer):
    """Trainer for LSAT dual LoRA. Computes KL regularization on long branch only."""

    def __init__(self, *args, continual_loss_weight=1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.continual_loss_weight = continual_loss_weight

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        outputs = model(**inputs)
        loss = outputs.loss

        if self.continual_loss_weight > 0:
            cl_total = torch.tensor(0.0, device=loss.device)
            cnt = 0
            for _, mod in model.named_modules():
                if isinstance(mod, DualContinualLoRALinear):
                    cl_loss, _ = mod.compute_continual_loss()
                    cl_total = cl_total + cl_loss
                    cnt += 1
            if cnt > 0:
                loss = loss + self.continual_loss_weight * (cl_total / cnt)

        return (loss, outputs) if return_outputs else loss


def _apply_train_defaults(cfg):
    from omegaconf import OmegaConf  # type: ignore

    defaults = OmegaConf.create(
        {
            "strategy": "t5_seq2seq",
            "global": {"seed": 42, "special_token_for_answer": None},
            "train": {
                "output_dir": "./ckpt/debug",
                "optim": "adamw_torch",
                "epochs": 4,
                "learning_rate": 2e-5,
                "batch_size": None,
                "per_device_batch_size": 8,
                "gradient_accumulation_steps": 2,
                "logging_step": 10,
                "warmup_ratio": 0.01,
                "lr_scheduler_type": "cosine",
                "save_and_eval_strategy": "epoch",
                "save_and_eval_steps": 1000,
                "weight_decay": 0.01,
                "model_max_length": 2048,
                "resume_from_checkpoint": None,
            },
            "dataset": {
                "tasks": "seqrec",
                "max_his_len": 20,
                "add_prefix": False,
                "his_sep": ", ",
                "only_train_response": False,
                "train_prompt_sample_num": "1",
                "train_data_sample_num": "-1",
                "valid_prompt_id": 0,
                "sample_valid": True,
                "valid_prompt_sample_num": 2,
                "data_path": "",
                "name": "",
                "index_file": "",
                "train_file": None,
                "valid_file": None,
                "test_file": None,
            },
            "model": {
                "t5_seq2seq": {"base_model": "", "tokenizer_max_length": 512, "init_from": ""},
                "decoder_only": {"base_model": "", "tokenizer_max_length": 512},
            },
            "pkm": {
                "decoder_only": {
                    "pk_is_enabled": False,
                    "pk_layers": "",
                    "pk_mem_n_keys": 128,
                    "pk_mem_heads": 4,
                    "pk_mem_knn": None,
                    "pk_mem_share_values": True,
                    "pk_mem_k_dim": 512,
                    "pk_mem_v_dim": -1,
                    "pk_swilu_projection": True,
                    "pk_value_fixed_lr": 0.001,
                    "pk_value_weight_decay": 0.0,
                    "pk_mem_gated": False,
                    "pk_peer_variant": False,
                    "pk_topk": 8,
                    "pk_mem_dim": None,
                    "pk_use_gating": False,
                }
            },
            "t5_seq2seq": {
                "pk_is_enabled": False,
                "pk_encoder_layers": "",
                "pk_decoder_layers": "",
                "pk_mem_n_keys": 128,
                "pk_mem_heads": 4,
                "pk_mem_knn": 32,
                "pk_mem_share_values": False,
                "pk_mem_k_dim": 512,
                "pk_mem_v_dim": -1,
                "pk_swilu_projection": True,
                "pk_value_fixed_lr": 0.001,
                "pk_mem_gated": False,
                "pk_peer_variant": False,
                "pk_topk": 8,
                "pk_mem_dim": None,
                "pk_use_gating": False,
                "pk_warmup_epochs": 10,
            },
            "continual": {
                "method": "pure",
                "stage_id": 0,
                "teacher_prev_path": "",
                "teacher_fwd_path": "",
                "piw_weight_file": "",
                "piw_weight_clip_min": 0.05,
                "piw_weight_clip_max": 0.95,
                "sail_stability_lambda": 1.0,
                "pisa_ratio": 0.2,
                "pisa_alpha": 1.0,
                "pisa_beta": 1.0,
                "lsat_branch": "short",
                "lsat_long_window_mode": "rolling_expand",
                "lsat_merge_mode": "en",
                "use_early_stopping": False,
                "early_stopping_patience": 8,
                "early_stopping_threshold": 1e-4,
                "early_stopping_min_epochs": 10,
            },
            "routing": {
                "enabled": False,
                "early_layers": [3],
                "recent_history_len": 2,
                "gate_l1_weight": 0.0,
                "aux_loss_weight": 0.0,
            },
        }
    )
    cfg = OmegaConf.merge(defaults, cfg)
    return cfg


def _load_cfg_from_cli(argv: List[str]):
    from omegaconf import OmegaConf  # type: ignore

    config_path, dotlist = _parse_config_and_overrides(argv)

    base = OmegaConf.create({})
    if config_path:
        path = os.path.expandvars(os.path.expanduser(config_path))
        base = OmegaConf.load(path)

    cli = OmegaConf.from_dotlist(dotlist) if dotlist else OmegaConf.create({})
    merged = OmegaConf.merge(base, cli)

    merged = _apply_train_defaults(merged)
    return merged


def _parse_int_list(v: Any):
    if v is None:
        return []
    if isinstance(v, (list, tuple)):
        return [int(x) for x in v]
    s = str(v).strip()
    if not s:
        return []
    return [int(x) for x in s.split(",") if x.strip()]


def _resolve_effective_per_device_batch_size(cfg) -> int:
    train_cfg = cfg.train

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    world_size = max(world_size, 1)

    global_bs = train_cfg.get("batch_size", None)
    if global_bs is None:
        per_device = int(train_cfg.per_device_batch_size)
        if per_device <= 0:
            raise ValueError(f"train.per_device_batch_size must be > 0, got {per_device}")
        return per_device

    global_bs = int(global_bs)
    if global_bs <= 0:
        raise ValueError(f"train.batch_size must be > 0, got {global_bs}")

    if global_bs % world_size != 0:
        raise ValueError(
            f"train.batch_size ({global_bs}) must be divisible by WORLD_SIZE ({world_size})."
        )

    per_device = global_bs // world_size
    if per_device <= 0:
        raise ValueError(
            f"Derived per-device batch size must be > 0, got {per_device} "
            f"(train.batch_size={global_bs}, WORLD_SIZE={world_size})."
        )
    return per_device


def _build_training_arguments(cfg, ddp: bool) -> transformers.TrainingArguments:
    train_cfg = cfg.train
    global_cfg = cfg["global"]

    effective_per_device_bs = _resolve_effective_per_device_batch_size(cfg)

    training_args_kwargs = dict(
        seed=int(global_cfg.seed),
        per_device_train_batch_size=int(effective_per_device_bs),
        per_device_eval_batch_size=int(effective_per_device_bs),
        gradient_accumulation_steps=int(train_cfg.gradient_accumulation_steps),
        warmup_ratio=float(train_cfg.warmup_ratio),
        num_train_epochs=float(train_cfg.epochs),
        learning_rate=float(train_cfg.learning_rate),
        weight_decay=float(train_cfg.weight_decay),
        lr_scheduler_type=str(train_cfg.lr_scheduler_type),
        logging_steps=int(train_cfg.logging_step),
        logging_dir=str(train_cfg.get("logging_dir", f"{train_cfg.output_dir}/runs")), # Support custom logging dir
        optim=str(train_cfg.optim),
        save_strategy=str(train_cfg.save_and_eval_strategy),
        eval_steps=int(train_cfg.save_and_eval_steps),
        save_steps=int(train_cfg.save_and_eval_steps),
        output_dir=str(train_cfg.output_dir),
        save_total_limit=5,
        load_best_model_at_end=True,
        ddp_find_unused_parameters=False if ddp else None,
        report_to=["tensorboard"],
        remove_unused_columns=False,
        eval_delay=1 if str(train_cfg.save_and_eval_strategy) == "epoch" else 2000,
    )

    ta_params = inspect.signature(transformers.TrainingArguments.__init__).parameters
    # safetensors: avoids transformers>=4.57 torch.load (requires torch>=2.6) in load_best_model_at_end
    if "save_safetensors" in ta_params:
        training_args_kwargs["save_safetensors"] = True

    if "evaluation_strategy" in ta_params:
        training_args_kwargs["evaluation_strategy"] = str(train_cfg.save_and_eval_strategy)
    else:
        training_args_kwargs["eval_strategy"] = str(train_cfg.save_and_eval_strategy)

    return transformers.TrainingArguments(**training_args_kwargs)


def _inject_pkm_into_t5_seq2seq(model: T5ForConditionalGeneration, cfg) -> None:
    pkm_cfg = cfg.pkm.get("t5_seq2seq", {})
    if not bool(pkm_cfg.get("pk_is_enabled") or False):
        return

    encoder_layers = set(_parse_int_list(pkm_cfg.get("pk_encoder_layers") or ""))
    decoder_layers = set(_parse_int_list(pkm_cfg.get("pk_decoder_layers") or ""))

    d_model = int(model.config.d_model)

    def _replace_block_ffn(block, layer_id: int, which: str) -> None:
        if not hasattr(block, "layer") or len(block.layer) < 1:
            raise ValueError(f"Unexpected T5 block structure for {which} layer {layer_id}")

        ff_layer = block.layer[-1]
        if not hasattr(ff_layer, "DenseReluDense"):
            raise ValueError(
                f"Cannot find DenseReluDense in {which} layer {layer_id}. "
                f"Got ff_layer={type(ff_layer)} with attrs={sorted(dir(ff_layer))}"
            )

        ff_layer.DenseReluDense = HashingMemory(
            input_dim=d_model,
            output_dim=d_model,
            mem_n_keys=int(pkm_cfg.get("pk_mem_n_keys") or 128),
            mem_heads=int(pkm_cfg.get("pk_mem_heads") or 4),
            mem_knn=int(pkm_cfg.get("pk_mem_knn") or 32),
            mem_share_values=bool(pkm_cfg.get("pk_mem_share_values") or False),
            mem_k_dim=int(pkm_cfg.get("pk_mem_k_dim") or 512),
            mem_v_dim=int(pkm_cfg.get("pk_mem_v_dim") or -1),
            swilu_projection=bool(pkm_cfg.get("pk_swilu_projection") or True),
            value_fixed_lr=float(pkm_cfg.get("pk_value_fixed_lr") or 0.001),
            mem_gated=bool(pkm_cfg.get("pk_mem_gated") or False),
            peer_variant=bool(pkm_cfg.get("pk_peer_variant") or False),
            topk=pkm_cfg.get("pk_topk"),
            mem_dim=pkm_cfg.get("pk_mem_dim"),
            mem_input_dropout=0.0,
            mem_query_dropout=0.0,
            mem_value_dropout=0.0,
        )
        ff_layer.DenseReluDense.layer_id = int(layer_id)

    if encoder_layers:
        for i, block in enumerate(model.encoder.block):
            if i in encoder_layers:
                _replace_block_ffn(block, i, which="encoder")

    if decoder_layers:
        for i, block in enumerate(model.decoder.block):
            if i in decoder_layers:
                _replace_block_ffn(block, i, which="decoder")


class PKMEpochCallback(transformers.TrainerCallback):
    def __init__(self):
        super().__init__()
        self.trainer = None
        self._writer = None

    def _ensure_writer(self, args):
        if self._writer is not None:
            return self._writer
        log_dir = getattr(args, "logging_dir", None)
        if not log_dir:
            return None
        self._writer = SummaryWriter(log_dir=str(log_dir))
        return self._writer

    def on_epoch_begin(self, args, state, control, **kwargs):
        PKMContext.set_training(True)
        PKMContext.set_epoch(int(state.epoch))
        PKMMonitor.reset()
        if state.is_world_process_zero:
            print(f"PKMContext: Epoch {PKMContext.get_epoch()}, Warmup? {PKMContext.is_warmup()}")

    def on_train_begin(self, args, state, control, **kwargs):
        PKMContext.set_training(True)
        PKMMonitor.init(device=args.device)
        if state.is_world_process_zero:
            self._ensure_writer(args)

    def on_epoch_end(self, args, state, control, **kwargs):
        data = PKMMonitor.get_and_reset()

        if not state.is_world_process_zero:
            return
        if data is None:
            return

        num_epochs = int(getattr(args, "num_train_epochs", 0) or 0)
        raw_epoch = getattr(state, "epoch", 0) or 0
        try:
            epoch_idx = int(raw_epoch) - 1
        except Exception:
            epoch_idx = 0
        epoch_idx = max(0, epoch_idx)
        if num_epochs > 0:
            epoch_idx = max(0, min(epoch_idx, num_epochs - 1))

        try:
            total = float(data.sum())
        except Exception:
            total = -1.0
        print(f"PKM Train_Activation_Epoch: epoch={epoch_idx} raw_epoch={raw_epoch} total={total}")

        writer = self._ensure_writer(args)
        if writer is None:
            return

        try:
            fig = PKMMonitor.plot_heatmap(data)
            writer.add_figure("PKM/Train_Activation_Epoch", fig, global_step=epoch_idx)
            writer.flush()
            plt.close(fig)
        except Exception:
            try:
                plt.close("all")
            except Exception:
                pass

    def on_train_end(self, args, state, control, **kwargs):
        if self._writer is not None:
            try:
                self._writer.flush()
                self._writer.close()
            except Exception:
                pass
            self._writer = None



def _load_state_dict_from_ckpt_dir(ckpt_path: str) -> Dict[str, torch.Tensor]:
    """Load checkpoint weights; prefer safetensors to avoid torch.load version gates."""
    safetensors_path = os.path.join(ckpt_path, "model.safetensors")
    index_path = os.path.join(ckpt_path, "model.safetensors.index.json")
    if os.path.isfile(safetensors_path):
        from safetensors.torch import load_file

        return load_file(safetensors_path, device="cpu")
    if os.path.isfile(index_path):
        from safetensors.torch import load_file

        with open(index_path, encoding="utf-8") as f:
            weight_map = json.load(f).get("weight_map", {})
        state_dict: Dict[str, torch.Tensor] = {}
        for shard in sorted(set(weight_map.values())):
            shard_path = os.path.join(ckpt_path, shard)
            state_dict.update(load_file(shard_path, device="cpu"))
        return state_dict

    weights_path = os.path.join(ckpt_path, "pytorch_model.bin")
    if os.path.isfile(weights_path):
        return torch.load(weights_path, map_location="cpu", weights_only=True)

    raise FileNotFoundError(
        f"No weights found in {ckpt_path} "
        "(expected model.safetensors, sharded safetensors, or pytorch_model.bin)"
    )


def _load_checkpoint_weights(model, ckpt_path: str, local_rank: int = 0):
    """Load weights from a saved checkpoint into an already-constructed model."""
    state_dict = _load_state_dict_from_ckpt_dir(ckpt_path)

    # If model has LoRA-wrapped Linear modules (ContinualLoRALinear / DualContinualLoRALinear),
    # remap state_dict keys from xx.weight -> xx.orig.weight so the underlying Linear weights
    # are loaded into the .orig submodule. This handles loading a non-LoRA-wrapped pretrained
    # ckpt (e.g., Pure-TIGER D0) into a LoRA-wrapped model.
    lora_module_prefixes = set()
    try:
        from modules.continual_lora import ContinualLoRALinear
        lora_module_prefixes |= {name for name, mod in model.named_modules()
                                 if isinstance(mod, ContinualLoRALinear)}
    except ImportError:
        pass
    try:
        from modules.continual_lora import DualContinualLoRALinear
        lora_module_prefixes |= {name for name, mod in model.named_modules()
                                 if isinstance(mod, DualContinualLoRALinear)}
    except ImportError:
        pass
    if lora_module_prefixes:
        remapped = {}
        for k, v in state_dict.items():
            new_k = k
            if "." in k:
                prefix, suffix = k.rsplit(".", 1)
                if prefix in lora_module_prefixes and suffix in ("weight", "bias"):
                    new_k = f"{prefix}.orig.{suffix}"
            remapped[new_k] = v
        state_dict = remapped
        if local_rank == 0:
            n_remapped = sum(1 for k in state_dict if ".orig." in k)
            print(f"[init] Remapped {n_remapped} keys for {len(lora_module_prefixes)} LoRA-wrapped modules")

    _TIED = ["encoder.embed_tokens.weight", "decoder.embed_tokens.weight", "lm_head.weight"]
    if "shared.weight" in state_dict:
        for k in _TIED:
            if k not in state_dict:
                state_dict[k] = state_dict["shared.weight"]
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    unexpected = [k for k in unexpected if not k.startswith("_aux_head.")]
    if local_rank == 0:
        if missing:
            print(f"[init] Missing keys (newly initialized): {missing}")
        if unexpected:
            print(f"[init] Unexpected keys (ignored): {unexpected}")


# =========================================================================
#  Continual Learning training path
# =========================================================================

def _train_pisa_full(cfg):
    step_a_cfg = copy.deepcopy(cfg)
    OmegaConf.update(step_a_cfg, "continual.pisa_enable_forward", False)
    OmegaConf.update(step_a_cfg, "continual.method", "pure")
    stage_id = int(cfg.continual.get("stage_id", 0))
    out_dir = str(cfg.train.output_dir)
    step_a_cfg.train.output_dir = os.path.join(out_dir, "stepA_fwd")
    train_continual_t5(step_a_cfg)

    step_b_cfg = copy.deepcopy(cfg)
    OmegaConf.update(step_b_cfg, "continual.pisa_enable_forward", False)
    step_b_cfg.train.output_dir = os.path.join(out_dir, "stepB_main")
    OmegaConf.update(step_b_cfg, "continual.teacher_fwd_path", str(step_a_cfg.train.output_dir))
    return train_continual_t5(step_b_cfg)


def train_continual_t5_peso(cfg) -> None:
    set_seed(int(cfg["global"].seed))

    if sys.platform == "linux":
        try:
            torch.multiprocessing.set_sharing_strategy("file_system")
        except (RuntimeError, OSError, ValueError):
            pass

    cfg = _route_continual_method(cfg)
    ensure_dir(str(cfg.train.output_dir))

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    ddp = world_size != 1
    local_rank = int(os.environ.get("LOCAL_RANK") or 0)
    device = torch.device("cuda", local_rank)

    cl_cfg = cfg.get("continual", {})
    stage_id = int(cl_cfg.get("stage_id", 0))
    num_blocks = int(cl_cfg.get("num_blocks", 5))
    lora_r = int(cl_cfg.get("lora_r", 8))
    lora_alpha = int(cl_cfg.get("lora_alpha", 16))
    lora_dropout = float(cl_cfg.get("lora_dropout", 0.05))
    peso_option = str(cl_cfg.get("peso_option", "kldiv_latest"))
    continual_loss_weight = float(cl_cfg.get("continual_loss_weight", 1.0))

    if local_rank == 0:
        from omegaconf import OmegaConf
        print(OmegaConf.to_yaml(cfg, resolve=True))

    base_model = str(cfg.model.t5_seq2seq.base_model)
    tokenizer_max_length = int(cfg.train.model_max_length)

    config = T5Config.from_pretrained(base_model)
    tokenizer = T5Tokenizer.from_pretrained(
        base_model, model_max_length=tokenizer_max_length)

    train_data, valid_data = load_datasets(cfg)

    add_num = tokenizer.add_tokens(train_data.datasets[0].get_new_tokens())
    config.vocab_size = len(tokenizer)

    if local_rank == 0:
        print(f"add {add_num} new token.")
        print(f"data num: {len(train_data)}")
        tokenizer.save_pretrained(str(cfg.train.output_dir))
        config.save_pretrained(str(cfg.train.output_dir))

    collator = Collator(cfg, tokenizer)

    model = T5ForConditionalGeneration.from_pretrained(
        base_model, config=config, ignore_mismatched_sizes=True)
    model.resize_token_embeddings(len(tokenizer))

    # Inject continual LoRA first (on top of pretrained base)
    apply_continual_lora(
        model, r=lora_r, alpha=lora_alpha, dropout=lora_dropout,
        num_blocks=num_blocks, option=peso_option)

    # Load LoRA state from previous stage if specified (restores A/B/A_matrices/B_matrices)
    init_from = str(cfg.model.t5_seq2seq.get("init_from", "") or "").strip()
    if init_from and os.path.isdir(init_from):
        lora_state_path = os.path.join(init_from, "lora_state.pt")
        if os.path.isfile(lora_state_path):
            if local_rank == 0:
                print(f"[peso] Loading LoRA state from {lora_state_path}")
            state_dict = torch.load(lora_state_path, map_location="cpu")

            # Expand empty ParameterLists to match saved state before loading
            for name, module in model.named_modules():
                if not isinstance(module, ContinualLoRALinear):
                    continue
                for list_attr in ("A_matrices", "B_matrices"):
                    plist = getattr(module, list_attr)
                    prefix = f"{name}.{list_attr}."
                    # Find all saved entries for this list
                    saved_indices = sorted([
                        int(k.split(prefix)[1].split(".")[0])
                        for k in state_dict if k.startswith(prefix)
                    ])
                    if not saved_indices:
                        continue
                    # Expand to match highest index + 1
                    target_len = max(saved_indices) + 1
                    while len(plist) < target_len:
                        # Create dummy with shape from first saved entry's state_dict shape
                        ref_key = f"{name}.{list_attr}.0"
                        ref_shape = state_dict[ref_key].shape if ref_key in state_dict else (1, 1)
                        plist.append(nn.Parameter(
                            torch.zeros(*ref_shape, device=device, dtype=model.dtype)
                            if len(plist) == 0
                            else torch.zeros_like(plist[0])))

            missing, unexpected = model.load_state_dict(state_dict, strict=False)
            if local_rank == 0:
                if missing:
                    print(f"[peso] Missing keys: {missing}")
                if unexpected:
                    print(f"[peso] Unexpected keys: {unexpected}")
        else:
            # Fallback: load merged weights (plain T5) into base, but LoRA starts fresh
            if local_rank == 0:
                print(f"[peso] No lora_state.pt found, loading merged weights from {init_from}")
            _load_checkpoint_weights(model, init_from, local_rank)

    set_current_block(model, stage_id)

    model.to(device)

    if local_rank == 0:
        print_trainable_parameters(model)

    if not ddp and torch.cuda.device_count() > 1:
        model.is_parallelizable = True
        model.model_parallel = True

    # Adaptive LR: PESO paper uses 0.1× base LR for blocks 1+ (stage_id > 0)
    if stage_id > 0:
        adaptive_lr = float(cfg.train.learning_rate) * 0.1
        OmegaConf.update(cfg, "train.learning_rate", adaptive_lr)
        if local_rank == 0:
            print(f"[peso] Adaptive LR for stage {stage_id}: {adaptive_lr}")

    training_args = _build_training_arguments(cfg, ddp=ddp)

    callbacks = []
    if cl_cfg.get("use_early_stopping", False):
        callbacks.append(MinEpochEarlyStoppingCallback(
            early_stopping_patience=int(cl_cfg.get("early_stopping_patience", 8)),
            early_stopping_threshold=float(cl_cfg.get("early_stopping_threshold", 1e-4)),
            min_epochs=int(cl_cfg.get("early_stopping_min_epochs", 10)),
        ))

    trainer = ContinualLoRATrainer(
        model=model,
        train_dataset=train_data,
        eval_dataset=valid_data,
        args=training_args,
        processing_class=tokenizer,
        data_collator=collator,
        callbacks=callbacks,
        continual_loss_weight=continual_loss_weight,
    )
    model.config.use_cache = False

    trainer.train(resume_from_checkpoint=cfg.train.get("resume_from_checkpoint", None))

    # Save adapter matrices into history and persist full LoRA state dict
    # for next stage continuation BEFORE merging for test.py compatibility
    save_current_matrices(model)
    torch.save(model.state_dict(), os.path.join(str(cfg.train.output_dir), "lora_state.pt"))

    # Merge LoRA into base weights and save as standard T5 for test.py loading
    model = merge_and_unwrap(model)

    trainer.save_state()
    trainer.save_model(output_dir=str(cfg.train.output_dir))

    if local_rank == 0:
        ensure_model_in_output_root(str(cfg.train.output_dir))


def train_continual_t5_lsat(cfg) -> None:
    """
    LSAT dual LoRA training: branch="long" trains with inherited LoRA + KL reg;
    branch="short" trains from-scratch each stage on current time block.
    """
    set_seed(int(cfg["global"].seed))
    if sys.platform == "linux":
        try:
            torch.multiprocessing.set_sharing_strategy("file_system")
        except (RuntimeError, OSError, ValueError):
            pass

    cfg = _route_continual_method(cfg)
    ensure_dir(str(cfg.train.output_dir))

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    ddp = world_size != 1
    local_rank = int(os.environ.get("LOCAL_RANK") or 0)
    device = torch.device("cuda", local_rank)

    cl_cfg = cfg.get("continual", {})
    stage_id = int(cl_cfg.get("stage_id", 0))
    branch = str(cl_cfg.get("lsat_branch", "short"))
    num_blocks = 5
    lora_r = int(cl_cfg.get("lora_r", 8))
    lora_alpha = int(cl_cfg.get("lora_alpha", 16))
    lora_dropout = float(cl_cfg.get("lora_dropout", 0.05))
    lora_option = "kldiv"
    continual_loss_weight = float(cl_cfg.get("continual_loss_weight", 1.0))

    if local_rank == 0:
        from omegaconf import OmegaConf
        print(OmegaConf.to_yaml(cfg, resolve=True))
        print(f"[LSAT] branch={branch}, stage={stage_id}")

    base_model = str(cfg.model.t5_seq2seq.base_model)
    tokenizer_max_length = int(cfg.train.model_max_length)
    config = T5Config.from_pretrained(base_model)
    tokenizer = T5Tokenizer.from_pretrained(base_model, model_max_length=tokenizer_max_length)

    train_data, valid_data = load_datasets(cfg)
    add_num = tokenizer.add_tokens(train_data.datasets[0].get_new_tokens())
    config.vocab_size = len(tokenizer)

    model = T5ForConditionalGeneration.from_pretrained(
        base_model, config=config, ignore_mismatched_sizes=True)
    model.resize_token_embeddings(len(tokenizer))

    if local_rank == 0:
        print(f"add {add_num} new token.")
        print(f"data num: {len(train_data)}")
        tokenizer.save_pretrained(str(cfg.train.output_dir))
        config.save_pretrained(str(cfg.train.output_dir))

    collator = Collator(cfg, tokenizer)

    # Inject dual LoRA
    apply_dual_lora(model, r=lora_r, alpha=lora_alpha, dropout=lora_dropout,
                    num_blocks=num_blocks, option=lora_option)

    # Load init_from: short branch loads base weights only (Pure-TIGER pretrained),
    # long branch additionally loads inherited LoRA state.
    init_from = str(cfg.model.t5_seq2seq.get("init_from", "") or "").strip()
    if init_from and os.path.isdir(init_from):
        # First, load base merged weights (relevant for both branches)
        lora_state_path_check = os.path.join(init_from, "lsat_long_lora.pt")
        if not os.path.isfile(lora_state_path_check):
            # init_from is a Pure-TIGER ckpt (base only), load merged weights
            if local_rank == 0:
                print(f"[LSAT {branch}] Loading base merged weights from {init_from}")
            _load_checkpoint_weights(model, init_from, local_rank)
    if branch == "long" and init_from and os.path.isdir(init_from):
        lora_state_path = os.path.join(init_from, "lsat_long_lora.pt")
        if os.path.isfile(lora_state_path):
            if local_rank == 0:
                print(f"[LSAT] Loading long LoRA state from {lora_state_path}")
            state_dict = torch.load(lora_state_path, map_location="cpu")
            for name, mod in model.named_modules():
                if not isinstance(mod, DualContinualLoRALinear):
                    continue
                for list_attr in ("long_A_matrices", "long_B_matrices",
                                  "short_A_matrices", "short_B_matrices"):
                    plist = getattr(mod, list_attr)
                    prefix = f"{name}.{list_attr}."
                    saved_keys = sorted(
                        (k for k in state_dict if k.startswith(prefix)),
                        key=lambda x: int(x.split(prefix)[-1].split(".")[0]))
                    if not saved_keys:
                        continue
                    max_idx = max(int(k.split(prefix)[-1].split(".")[0])
                                  for k in saved_keys)
                    while len(plist) <= max_idx:
                        ref_shape = state_dict[saved_keys[0]].shape
                        if len(plist) == 0:
                            plist.append(nn.Parameter(
                                torch.zeros(*ref_shape, device=device,
                                            dtype=model.dtype)))
                        else:
                            plist.append(nn.Parameter(
                                torch.zeros_like(plist[0])))
            missing, unexpected = model.load_state_dict(state_dict, strict=False)
            if local_rank == 0:
                if missing:
                    print(f"[LSAT] Missing keys: {len(missing)}")
        else:
            if local_rank == 0:
                print(f"[LSAT] No long LoRA state at {lora_state_path}, "
                      "long branch starts fresh")

    # Set active branch
    set_dual_current_block(model, stage_id, branch)

    model.to(device)
    if local_rank == 0:
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(f"trainable params: {trainable:,d} / {total:,d} "
              f"({100*trainable/total:.2f}%)")

    if not ddp and torch.cuda.device_count() > 1:
        model.is_parallelizable = True
        model.model_parallel = True

    training_args = _build_training_arguments(cfg, ddp=ddp)

    callbacks = []
    if cl_cfg.get("use_early_stopping", False):
        callbacks.append(MinEpochEarlyStoppingCallback(
            early_stopping_patience=int(cl_cfg.get("early_stopping_patience", 8)),
            early_stopping_threshold=float(cl_cfg.get("early_stopping_threshold", 1e-4)),
            min_epochs=int(cl_cfg.get("early_stopping_min_epochs", 10)),
        ))

    trainer = LSATLoRATrainer(
        model=model, train_dataset=train_data, eval_dataset=valid_data,
        args=training_args, processing_class=tokenizer, data_collator=collator,
        callbacks=callbacks, continual_loss_weight=continual_loss_weight,
    )
    model.config.use_cache = False
    trainer.train(resume_from_checkpoint=cfg.train.get("resume_from_checkpoint", None))

    # Save adapter history
    save_dual_current_matrices(model)

    # Save full LoRA state before merging (for next stage + TA fusion)
    lora_save_name = f"lsat_{branch}_lora.pt"
    torch.save(model.state_dict(),
               os.path.join(str(cfg.train.output_dir), lora_save_name))

    # Merge active branch into base + unwrap for test.py
    model = merge_dual_and_unwrap(model, branch=branch)
    trainer.save_state()
    trainer.save_model(output_dir=str(cfg.train.output_dir))

    if local_rank == 0:
        ensure_model_in_output_root(str(cfg.train.output_dir))


def train_continual_t5(cfg) -> None:
    set_seed(int(cfg["global"].seed))

    # NFS deadlock prevention
    if sys.platform == "linux":
        try:
            torch.multiprocessing.set_sharing_strategy("file_system")
        except (RuntimeError, OSError, ValueError):
            pass

    # PISA stepA pipeline
    cl_cfg = cfg.get("continual", {})
    method = str(cl_cfg.get("method", "pure"))
    if method == "pisa" and cl_cfg.get("pisa_enable_forward", False):
        return _train_pisa_full(cfg)

    cfg = _route_continual_method(cfg)
    ensure_dir(str(cfg.train.output_dir))

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    ddp = world_size != 1
    local_rank = int(os.environ.get("LOCAL_RANK") or 0)
    device = torch.device("cuda", local_rank)

    if local_rank == 0:
        from omegaconf import OmegaConf
        print(OmegaConf.to_yaml(cfg, resolve=True))

    base_model = str(cfg.model.t5_seq2seq.base_model)
    tokenizer_max_length = int(cfg.train.model_max_length)

    config = T5Config.from_pretrained(base_model)
    tokenizer = T5Tokenizer.from_pretrained(
        base_model,
        model_max_length=tokenizer_max_length,
    )

    train_data, valid_data = load_datasets(cfg)

    add_num = tokenizer.add_tokens(train_data.datasets[0].get_new_tokens())
    config.vocab_size = len(tokenizer)

    if local_rank == 0:
        print("add {} new token.".format(add_num))
        print("data num:", len(train_data))
        tokenizer.save_pretrained(str(cfg.train.output_dir))
        config.save_pretrained(str(cfg.train.output_dir))

    collator = Collator(cfg, tokenizer)

    model = T5ForConditionalGeneration.from_pretrained(
        base_model, config=config, ignore_mismatched_sizes=True
    )
    model.resize_token_embeddings(len(tokenizer))

    # Load weights from previous checkpoint if specified
    init_from = str(cfg.model.t5_seq2seq.get("init_from", "") or "").strip()
    if init_from and os.path.isdir(init_from):
        if local_rank == 0:
            print(f"[continual] Loading weights from {init_from}")
        _load_checkpoint_weights(model, init_from, local_rank)

    model.to(device)

    if local_rank == 0:
        print(model)

    if not ddp and torch.cuda.device_count() > 1:
        model.is_parallelizable = True
        model.model_parallel = True

    # Build TrainingArguments with CL method injected
    training_args = _build_training_arguments(cfg, ddp=ddp)

    # Inject continual keys into training_args for ContrastiveTrainer.compute_loss
    continual_keys = [
        "continual_method", "stage_id",
        "teacher_prev_path", "teacher_fwd_path",
        "piw_weight_file", "piw_weight_clip_min", "piw_weight_clip_max",
        "sail_stability_lambda",
        "pisa_ratio", "pisa_alpha", "pisa_beta",
        "lsat_branch", "lsat_long_window_mode", "lsat_merge_mode",
    ]
    for k in continual_keys:
        val = cl_cfg.get(k, None)
        if val is not None:
            setattr(training_args, k, val)
    # Also set method explicitly
    setattr(training_args, "continual_method", method)
    setattr(training_args, "stage_id", int(cl_cfg.get("stage_id", 0)))

    if local_rank == 0:
        print(
            f"[ASSERT] injected continual args into Trainer: "
            f"method={method}, stage={cl_cfg.get('stage_id', 'NA')}"
        )

    callbacks = []
    if cl_cfg.get("use_early_stopping", False):
        callbacks.append(
            MinEpochEarlyStoppingCallback(
                early_stopping_patience=int(cl_cfg.get("early_stopping_patience", 8)),
                early_stopping_threshold=float(cl_cfg.get("early_stopping_threshold", 1e-4)),
                min_epochs=int(cl_cfg.get("early_stopping_min_epochs", 10)),
            )
        )

    trainer = ContrastiveTrainer(
        model=model,
        train_dataset=train_data,
        eval_dataset=valid_data,
        args=training_args,
        processing_class=tokenizer,
        data_collator=collator,
        callbacks=callbacks,
    )
    model.config.use_cache = False

    trainer.train(resume_from_checkpoint=cfg.train.get("resume_from_checkpoint", None))
    trainer.save_state()
    trainer.save_model(output_dir=str(cfg.train.output_dir))

    if local_rank == 0:
        ensure_model_in_output_root(str(cfg.train.output_dir))


def train_t5_seq2seq(cfg) -> None:
    set_seed(int(cfg["global"].seed))
    ensure_dir(str(cfg.train.output_dir))

    PKMContext.set_warmup_epochs(int(cfg.pkm.t5_seq2seq.get("pk_warmup_epochs", 0)))

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    ddp = world_size != 1
    local_rank = int(os.environ.get("LOCAL_RANK") or 0)
    device = torch.device("cuda", local_rank)

    if local_rank == 0:
        from omegaconf import OmegaConf  # type: ignore

        print(OmegaConf.to_yaml(cfg, resolve=True))

    base_model = str(cfg.model.t5_seq2seq.base_model)
    tokenizer_max_length = int(cfg.train.model_max_length)

    config = T5Config.from_pretrained(base_model)
    tokenizer = T5Tokenizer.from_pretrained(
        base_model,
        model_max_length=tokenizer_max_length,
    )

    train_data, valid_data = load_datasets(cfg)

    add_num = tokenizer.add_tokens(train_data.datasets[0].get_new_tokens())
    config.vocab_size = len(tokenizer)

    if local_rank == 0:
        print("add {} new token.".format(add_num))
        print("data num:", len(train_data))
        tokenizer.save_pretrained(str(cfg.train.output_dir))
        config.save_pretrained(str(cfg.train.output_dir))
        print(train_data[100])
        print(valid_data[100])

    collator = Collator(cfg, tokenizer)

    model = T5ForConditionalGeneration(config)
    model.resize_token_embeddings(len(tokenizer))
    _inject_pkm_into_t5_seq2seq(model, cfg)

    # Cross-attention routing: different decoder layers attend to early vs recent history
    routing_cfg = OmegaConf.to_container(cfg.get("routing", OmegaConf.create({})), resolve=True) or {}
    early_layers = set(int(x) for x in (routing_cfg.get("early_layers") or [3]))
    if routing_cfg.get("enabled", False):
        enable_cross_attention_routing(model, early_layers=early_layers)
        if local_rank == 0:
            print(f"[routing] enabled, early_layers={sorted(early_layers)}")

    aux_w = float(routing_cfg.get("aux_loss_weight", 0))
    if aux_w > 0:
        enable_aux_prediction_head(model, early_layers=early_layers)
        if local_rank == 0:
            print(f"[aux] prediction head on layers {sorted(early_layers)}, weight={aux_w}")
    # Load weights: from previous checkpoint (continual) or random init (D0)
    init_from = str(cfg.model.t5_seq2seq.get("init_from", "") or "").strip()
    if init_from and os.path.isdir(init_from):
        if local_rank == 0:
            print(f"[continual] Loading weights from {init_from}")
        _load_checkpoint_weights(model, init_from, local_rank)
    else:
        if local_rank == 0:
            print("[init] Random initialization (D0)")

    model.to(device)

    if local_rank == 0:
        print(model)

    if not ddp and torch.cuda.device_count() > 1:
        model.is_parallelizable = True
        model.model_parallel = True

    # Read routing/gate config
    gate_l1_weight = float(
        OmegaConf.to_container(cfg.get("routing", OmegaConf.create({})), resolve=True).get("gate_l1_weight", 0.0)
    )
    aux_loss_weight = float(
        OmegaConf.to_container(cfg.get("routing", OmegaConf.create({})), resolve=True).get("aux_loss_weight", 0.0)
    )

    original_forward = model.forward
    def forward_with_context(*args, **kwargs):
        PKMContext.set_training(bool(getattr(model, "training", True)))
        if "group_ids" in kwargs:
            PKMContext.set_group_ids(kwargs.pop("group_ids"))
        kwargs.pop("num_items_in_batch", None)

        # Clear aux hidden before forward
        if hasattr(model, "_aux_hidden"):
            model._aux_hidden = None

        output = original_forward(*args, **kwargs)

        if model.training and hasattr(output, "loss") and output.loss is not None:
            # Add L1 regularization on PKM gate values
            if gate_l1_weight > 0:
                l1_sum = torch.tensor(0.0, device=output.loss.device)
                for module in model.modules():
                    if isinstance(module, HashingMemory) and hasattr(module, "_last_gate_vals"):
                        l1_sum = l1_sum + module._last_gate_vals.abs().mean()
                if l1_sum > 0:
                    output.loss = output.loss + gate_l1_weight * l1_sum

            # Add auxiliary prediction loss from early layer
            if aux_loss_weight > 0 and hasattr(model, "_aux_head") and model._aux_hidden is not None:
                labels = kwargs.get("labels", None)
                if labels is not None:
                    aux_loss = model._aux_head(model._aux_hidden, labels)
                    output.loss = output.loss + aux_loss_weight * aux_loss

        return output
    model.forward = forward_with_context

    monitor_callback = PKMEpochCallback()
    trainer = transformers.Trainer(
        model=model,
        train_dataset=train_data,
        eval_dataset=valid_data,
        args=_build_training_arguments(cfg, ddp=ddp),
        processing_class=tokenizer,
        data_collator=collator,
        callbacks=[monitor_callback],
    )
    monitor_callback.trainer = trainer
    model.config.use_cache = False

    trainer.train(resume_from_checkpoint=cfg.train.resume_from_checkpoint)
    trainer.save_state()
    trainer.save_model(output_dir=str(cfg.train.output_dir))


def _build_optimizer_with_pkm(model: torch.nn.Module, cfg) -> torch.optim.Optimizer:
    base_lr = float(cfg.train.learning_rate)
    base_wd = float(cfg.train.weight_decay)
    pk_value_wd = float(cfg.pkm.decoder_only.get("pk_value_weight_decay") or 0.0)

    regular_decay = []
    regular_no_decay = []
    pk_decay = []
    pk_no_decay = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue

        is_pk_value = bool(getattr(p, "pk_value_param", False))
        no_decay = (p.ndim == 1) or name.endswith(".bias")

        if is_pk_value:
            if no_decay:
                pk_no_decay.append(p)
            else:
                pk_decay.append(p)
        else:
            if no_decay:
                regular_no_decay.append(p)
            else:
                regular_decay.append(p)

    param_groups = []
    if regular_decay:
        param_groups.append({"params": regular_decay, "lr": base_lr, "weight_decay": base_wd})
    if regular_no_decay:
        param_groups.append({"params": regular_no_decay, "lr": base_lr, "weight_decay": 0.0})

    pk_lr = None
    for p in pk_decay + pk_no_decay:
        maybe = getattr(p, "fixed_lr", None)
        if maybe is not None:
            pk_lr = float(maybe)
            break
    if pk_lr is None:
        pk_lr = base_lr

    if pk_decay:
        param_groups.append({"params": pk_decay, "lr": pk_lr, "weight_decay": pk_value_wd})
    if pk_no_decay:
        param_groups.append({"params": pk_no_decay, "lr": pk_lr, "weight_decay": 0.0})

    return torch.optim.AdamW(param_groups)

class PKMDiagnosticsCallback(transformers.TrainerCallback):
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return
        model = kwargs.get("model", None)
        if model is None:
            return

        per_layer = []
        for m in model.modules():
            if isinstance(m, HashingMemory) and hasattr(m, "_last_stats"):
                layer_id = getattr(m, "layer_id", None)
                stats = getattr(m, "_last_stats", None)
                if not isinstance(stats, dict):
                    continue
                per_layer.append(stats)
                if layer_id is not None:
                    for k, v in stats.items():
                        logs[f"pkm/layer{layer_id}/{k}"] = v

        if per_layer:
            keys = sorted(set().union(*[d.keys() for d in per_layer]))
            for k in keys:
                vs = [d[k] for d in per_layer if k in d]
                if vs:
                    logs[f"pkm/{k}"] = float(sum(vs) / len(vs))

def train_decoder_only(cfg) -> None:
    set_seed(int(cfg["global"].seed))
    ensure_dir(str(cfg.train.output_dir))

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    ddp = world_size != 1
    local_rank = int(os.environ.get("LOCAL_RANK") or 0)
    device = torch.device("cuda", local_rank)

    if local_rank == 0:
        from omegaconf import OmegaConf  # type: ignore

        print(OmegaConf.to_yaml(cfg, resolve=True))

    model_cfg = cfg.model.decoder_only
    pkm_cfg = cfg.pkm.decoder_only

    base_model = str(model_cfg.base_model)

    tokenizer = T5Tokenizer.from_pretrained(
        base_model,
        model_max_length=int(cfg.train.model_max_length),
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = 0

    train_data, valid_data = load_datasets(cfg)
    add_num = tokenizer.add_tokens(train_data.datasets[0].get_new_tokens())
    if local_rank == 0:
        print(f"add {add_num} new token.")

    pk_layers = _parse_int_list(pkm_cfg.get("pk_layers") or "")
    pk_use_gating = bool(pkm_cfg.get("pk_use_gating") or pkm_cfg.get("pk_mem_gated") or False)

    pk_topk = pkm_cfg.get("pk_topk")
    pk_mem_dim = pkm_cfg.get("pk_mem_dim")

    config = DecoderOnlyConfig(
        vocab_size=len(tokenizer),
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id or tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id or 1,
        max_seq_len=int(model_cfg.max_seq_len),
        d_model=int(model_cfg.d_model),
        n_layers=int(model_cfg.n_layers),
        head_dim=model_cfg.head_dim,
        n_heads=int(model_cfg.n_heads),
        n_kv_heads=model_cfg.n_kv_heads,
        multiple_of=int(model_cfg.multiple_of),
        ffn_dim_multiplier=model_cfg.ffn_dim_multiplier,
        ffn_dim=int(model_cfg.ffn_dim),
        dropout=float(model_cfg.dropout),
        rope_theta=float(model_cfg.rope_theta),
        init_base_std=model_cfg.init_base_std,
        init_std_factor=str(model_cfg.init_std_factor),
        pk_is_enabled=bool(pkm_cfg.pk_is_enabled),
        pk_layers=pk_layers,
        pk_mem_n_keys=int(pkm_cfg.pk_mem_n_keys),
        pk_mem_heads=int(pkm_cfg.pk_mem_heads),
        pk_mem_knn=pkm_cfg.pk_mem_knn,
        pk_mem_share_values=bool(pkm_cfg.pk_mem_share_values),
        pk_mem_k_dim=int(pkm_cfg.pk_mem_k_dim),
        pk_mem_v_dim=int(pkm_cfg.pk_mem_v_dim),
        pk_swilu_projection=bool(pkm_cfg.pk_swilu_projection),
        pk_value_fixed_lr=float(pkm_cfg.pk_value_fixed_lr),
        pk_value_weight_decay=float(pkm_cfg.pk_value_weight_decay),
        pk_mem_gated=bool(pkm_cfg.pk_mem_gated or pk_use_gating),
        pk_peer_variant=bool(pkm_cfg.pk_peer_variant),
        pk_topk=int(pk_topk) if pk_topk is not None else 8,
        pk_mem_dim=int(pk_mem_dim) if pk_mem_dim is not None else None,
        pk_use_gating=pk_use_gating,
    )

    if local_rank == 0:
        tokenizer.save_pretrained(str(cfg.train.output_dir))
        config.save_pretrained(str(cfg.train.output_dir))

    collator = Collator(cfg, tokenizer)

    model = DecoderOnlyForCausalLM(config)
    model.to(device)

    optimizer = _build_optimizer_with_pkm(model, cfg)

    trainer = transformers.Trainer(
        model=model,
        train_dataset=train_data,
        eval_dataset=valid_data,
        args=_build_training_arguments(cfg, ddp=ddp),
        processing_class=tokenizer,
        data_collator=collator,
        optimizers=(optimizer, None),
        callbacks=[PKMDiagnosticsCallback()],
    )

    trainer.train(resume_from_checkpoint=cfg.train.resume_from_checkpoint)
    trainer.save_state()
    trainer.save_model(output_dir=str(cfg.train.output_dir))


def main() -> None:
    cfg = _load_cfg_from_cli(sys.argv[1:])

    # Route to CL path if continual method is explicitly set
    continual_method = str(cfg.get("continual", {}).get("method", "pure"))
    if continual_method == "peso":
        train_continual_t5_peso(cfg)
        return
    if continual_method == "lsat":
        train_continual_t5_lsat(cfg)
        return
    if continual_method != "pure":
        train_continual_t5(cfg)
        return

    strategy = str(cfg.get("strategy") or "t5_seq2seq")
    if strategy == "t5_seq2seq":
        train_t5_seq2seq(cfg)
        return

    if strategy == "decoder_only":
        train_decoder_only(cfg)
        return

    raise ValueError(f"Unknown strategy: {strategy}")


if __name__ == "__main__":
    main()