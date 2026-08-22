#!/usr/bin/env python3
"""
Training runner for delta-set analysis.

Sweeps over (train_max_his_len, test_max_his_len, pk_is_enabled) combos.
For each combo:
  1. Train D0→D3, test D1→D4 (group files)
  2. Save per-sample prediction JSONL alongside aggregate logs
  3. Delete checkpoint immediately after testing (ckpt lives in $PWD/ckpt/)

Usage:
    CUDA_VISIBLE_DEVICES=0 python docs/run_delta_set_sweep.py --num_workers 1 --worker_id 0

The sweep is defined inline in _DELTA_COMBOS below (no external YAML needed).
"""

import argparse
import glob
import json
import os
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# Sweep definition
# Each entry is one experiment configuration.
# Fields: train_h, test_h, pk (bool), label, routing (dict, optional)
# ---------------------------------------------------------------------------
_DELTA_COMBOS = [
    # === Group 0: Baselines (from previous sweep) ===
    {"train_h": 2,  "test_h": 2,  "pk": False, "label": "h2_t5"},
    {"train_h": 10, "test_h": 10, "pk": False, "label": "h10_t5"},
    {"train_h": 10, "test_h": 10, "pk": True,  "label": "h10_pkm"},

    # === Group 1: Cross-Attention Routing (FFN only) ===
    # 1a: routing + standard FFN, h=10
    {"train_h": 10, "test_h": 10, "pk": False, "label": "h10_route_ffn",
     "routing": {"enabled": True, "early_layers": [3], "recent_history_len": 2}},
    # 1b: routing + h=2 (sanity check — early mask is empty)
    {"train_h": 2,  "test_h": 2,  "pk": False, "label": "h2_route_ffn",
     "routing": {"enabled": True, "early_layers": [3], "recent_history_len": 2}},

    # === Group 2: Routing + PKM ===
    # 2a: routing + PKM on early layer
    {"train_h": 10, "test_h": 10, "pk": True,  "label": "h10_route_pkm",
     "routing": {"enabled": True, "early_layers": [3], "recent_history_len": 2}},
    # 2b: routing + PKM + gated residual + L1
    {"train_h": 10, "test_h": 10, "pk": True,  "label": "h10_route_pkm_gate",
     "routing": {"enabled": True, "early_layers": [3], "recent_history_len": 2,
                 "gate_l1_weight": 0.01},
     "pk_extra": {"pk_mem_gated": True}},

    # === Group 3: Auxiliary Loss ===
    # 3a: routing + FFN + aux loss
    {"train_h": 10, "test_h": 10, "pk": False, "label": "h10_route_ffn_aux",
     "routing": {"enabled": True, "early_layers": [3], "recent_history_len": 2,
                 "aux_loss_weight": 0.1}},
    # 3b: routing + PKM + gate + aux loss (full combo)
    {"train_h": 10, "test_h": 10, "pk": True,  "label": "h10_route_pkm_gate_aux",
     "routing": {"enabled": True, "early_layers": [3], "recent_history_len": 2,
                 "gate_l1_weight": 0.01, "aux_loss_weight": 0.1},
     "pk_extra": {"pk_mem_gated": True}},
    # === Group 4: Routing + PKM + Aux (no gate) ===
    # 4a: routing + PKM + aux loss, without gated residual
    {"train_h": 10, "test_h": 10, "pk": True,  "label": "h10_route_pkm_aux",
     "routing": {"enabled": True, "early_layers": [3], "recent_history_len": 2,
                 "aux_loss_weight": 0.1}},
    # === Group 5: Aux only (no routing) ===
    # 5a: aux loss only, no cross-attention routing
    {"train_h": 10, "test_h": 10, "pk": False, "label": "h10_aux",
     "routing": {"enabled": False, "early_layers": [3],
                 "aux_loss_weight": 0.1}},
    # 5b: PKM + aux loss, no routing
    {"train_h": 10, "test_h": 10, "pk": True,  "label": "h10_pkm_aux",
     "routing": {"enabled": False, "early_layers": [3],
                 "aux_loss_weight": 0.1}},
]

# ---------------------------------------------------------------------------
# CL method combos — each uses its own YAML config file
# Fields: label, config (YAML basename), method (continual.method value)
# ---------------------------------------------------------------------------
_CL_COMBOS = {
    "pure":   {"config": "best_pure",        "method": "pure"},
    "icl":    {"config": "best_icl",         "method": "icl"},
    "replay": {"config": "best_replay_pure", "method": "replay"},
    "lsat":   {"config": "good_lsat",        "method": "lsat"},
    "lsat_bs384": {"config": "good_lsat_bs384", "method": "lsat"},
    "sail":   {"config": "good_sail_piw",    "method": "sail_piw"},
    "pisa":   {"config": "good_pisa",        "method": "pisa"},
    "peso":   {"config": "good_peso",        "method": "peso"},
}


def _resolve_cl_ckpt(method: str, ckpt_dir: Path, stage: int, lsat_branch: str = "") -> Path:
    """Return the effective ckpt path after _route_continual_method rewrites output_dir."""
    if method == "sail_piw":
        return ckpt_dir / "continual" / "sail_piw" / f"stage{stage}"
    elif method == "pisa":
        return ckpt_dir / "stepB_main" / "continual" / "pisa" / f"stage{stage}"
    elif method == "lsat":
        return ckpt_dir / "continual" / f"lsat_{lsat_branch}" / f"stage{stage}"
    elif method == "peso":
        return ckpt_dir / "continual" / "peso" / f"stage{stage}"
    else:
        return ckpt_dir


def _resolve_cl_train_csv(config: str, train_d: int, data_root: str, dataset: str, time_range: str) -> str:
    """Replay method uses Replay-TIGER mixed data for D1+."""
    if config == "best_replay_pure" and train_d != 0:
        return f"{data_root}/Replay-TIGER_D{train_d}/{dataset}_5_{time_range}.csv"
    return f"{data_root}/D{train_d}/{dataset}_5_{time_range}.csv"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def append_jsonl(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def run_cmd(cmd: List[str], env: Dict[str, str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as f:
        p = subprocess.Popen(
            cmd, env=env,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace", bufsize=1,
        )
        assert p.stdout is not None
        for line in p.stdout:
            f.write(line)
            f.flush()
            print(line, end="", flush=True)
        p.wait()
    return int(p.returncode or 0)


def run_cmd_async(cmd: List[str], env: Dict[str, str], log_path: Path):
    """Launch cmd, redirect stdout/stderr to log_path. Returns (Popen, file_handle).
    Use wait_cmd_async() to block until completion."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fout = log_path.open("w")
    p = subprocess.Popen(
        cmd, env=env,
        stdout=fout, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1,
    )
    return p, fout


def wait_cmd_async(p, fout) -> int:
    p.wait()
    fout.close()
    return int(p.returncode or 0)


def _build_long_csv(data_root: Path, train_d: int, dataset: str, time_range: str) -> Path:
    """For LSAT long branch: at D{t>=1}, concat D0..D{t-1} csvs into a single file.
    At D0, return the original D0 csv (no prior periods)."""
    src_csv = lambda d: data_root / f"D{d}" / f"{dataset}_5_{time_range}.csv"
    if train_d == 0:
        return src_csv(0)
    out_path = data_root / f"D{train_d}" / f"{dataset}_long_concat_D0toD{train_d - 1}.csv"
    # Idempotent: rebuild if missing or stale
    if not out_path.exists():
        with out_path.open("w") as fout:
            for prev_d in range(train_d):
                src = src_csv(prev_d)
                with src.open() as fin:
                    lines = fin.readlines()
                    if prev_d == 0:
                        fout.writelines(lines)            # include header
                    else:
                        fout.writelines(lines[1:])        # skip duplicate header
    return out_path




def key_for_combo(combo: Dict[str, Any]) -> str:
    return json.dumps({k: combo[k] for k in sorted(combo)}, sort_keys=True)


def load_seen(result_jsonl: Path) -> set:
    if not result_jsonl.is_file():
        return set()
    seen = set()
    for line in result_jsonl.read_text(errors="ignore").splitlines():
        try:
            obj = json.loads(line)
            seen.add(obj.get("label", ""))
        except Exception:
            pass
    return seen


def _make_train_env(env_base):
    """For non-LSAT methods: pin train.py to first visible GPU so DDP is not auto-triggered.
    Eval phase still uses all visible GPUs via parallel patch."""
    import os as _os
    raw = env_base.get("CUDA_VISIBLE_DEVICES") or _os.environ.get("CUDA_VISIBLE_DEVICES", "0")
    first = raw.split(",")[0].strip() or "0"
    return {**env_base, "CUDA_VISIBLE_DEVICES": first}


def _run_cl_combo(args, combo: Dict[str, Any], label: str, env_base: Dict[str, str],
                  repo_root: Path, result_jsonl: Path, status_jsonl: Path,
                  per_sample_root: Path) -> None:
    """Run a CL method combo: train D0→D3, test D1→D4."""
    config_name = combo["config"]
    method = combo["method"]
    config_file = str(repo_root / "configs" / f"{config_name}.yaml")

    run_tag = f"cl_{label}"
    run_ckpt_root = Path(args.ckpt_root) / args.dataset / "cl" / run_tag
    run_log_root = repo_root / "log" / args.dataset / "cl" / run_tag
    train_log_dir = run_log_root / "train"
    test_log_dir = run_log_root / "test"
    train_log_dir.mkdir(parents=True, exist_ok=True)
    test_log_dir.mkdir(parents=True, exist_ok=True)

    params_json = run_log_root / "params.json"
    run_log_root.mkdir(parents=True, exist_ok=True)
    params_json.write_text(json.dumps({
        "dataset": args.dataset,
        "label": label,
        "run_tag": run_tag,
        "config": config_name,
        "method": method,
    }, ensure_ascii=False, indent=2))

    append_jsonl(status_jsonl, {
        "created_at": utc_now(), "status": "start",
        "label": label, "combo": combo, "run_tag": run_tag,
    })

    if args.dry_run:
        print(f"[dry_run] would run: {run_tag} (config={config_name})")
        return

    failed = False
    prev_ckpt = None
    prev_eff = None
    prev_eff_long = None  # LSAT long branch needs separate tracking

    # If --start_stage N, assume prev D{N-1} ckpt exists and use as prev_eff
    if args.start_stage > 0:
        prev_stage_ckpt = run_ckpt_root / f"D{args.start_stage - 1}"
        prev_eff = str(prev_stage_ckpt) if prev_stage_ckpt.exists() else None
        if prev_eff:
            print(f"[start_stage={args.start_stage}] using prev_eff={prev_eff}")
        else:
            print(f"WARN: --start_stage {args.start_stage} but {prev_stage_ckpt} not found")

    for train_d in range(args.start_stage, 4):
        test_d = train_d + 1
        cur_ckpt = run_ckpt_root / f"D{train_d}"
        cur_ckpt.mkdir(parents=True, exist_ok=True)

        train_csv = _resolve_cl_train_csv(config_name, train_d, args.data_root, args.dataset, args.time_range)
        base_cmd = [
            "python", "-u", "train.py",
            f"config={config_file}",
            "strategy=t5_seq2seq",
            f"train.output_dir={cur_ckpt}",
            f"dataset.data_path={args.amazon_root}",
            f"dataset.name={args.dataset}",
            f"dataset.train_file={train_csv}",
            f"dataset.valid_file={train_csv}",
            f"dataset.test_file={train_csv}",
            f"dataset.index_file={args.index_file}",
            "train.logging_step=1",
            "train.save_and_eval_strategy=steps",
            "train.save_and_eval_steps=999999999",
            "train.save_total_limit=1",
            f"continual.stage_id={train_d}",
            "model.t5_seq2seq.base_model={base}",
        ]

        if method == "lsat":
            lora_opts = [
                "continual.lora_r=8",
                "continual.lora_alpha=16",
                "continual.lora_dropout=0.05",
                "continual.continual_loss_weight=1.0",
            ]

            # ── Short branch: always from-scratch (pretrained base, fresh LoRA each stage) ──
            short_base = args.base_model
            cmd_s = [a.format(base=short_base) for a in base_cmd] + [
                "continual.lsat_branch=short",
                "continual.method=lsat",
            ] + lora_opts
            # Short branch never inherits LoRA state, but ALWAYS uses pretrained base (init_from_d0)
            cmd_s = [a for a in cmd_s if not a.startswith("model.t5_seq2seq.init_from=")]
            if args.init_from_d0:
                cmd_s.append(f"model.t5_seq2seq.init_from={args.init_from_d0}")
            else:
                cmd_s.append("model.t5_seq2seq.init_from=")
            # ── Long branch: inherits from previous long stage ──
            long_base = args.base_model
            long_init = prev_eff_long if prev_eff_long else ""
            cmd_l = [a.format(base=long_base) for a in base_cmd] + [
                "continual.lsat_branch=long",
                "continual.method=lsat",
            ] + lora_opts
            if long_init:
                cmd_l.append(f"model.t5_seq2seq.init_from={long_init}")
            elif args.init_from_d0:
                cmd_l.append(f"model.t5_seq2seq.init_from={args.init_from_d0}")
            else:
                cmd_l.append("model.t5_seq2seq.init_from=")

            # ── Long branch: use D0..D{t-1} concatenated csv ──
            long_csv = _build_long_csv(Path(args.data_root), train_d,
                                       args.dataset, args.time_range)
            cmd_l = [a if not a.startswith("dataset.train_file=")
                     else f"dataset.train_file={long_csv}" for a in cmd_l]
            print(f"[LSAT D{train_d}] long branch train_file={long_csv}")

            # ── Parallel: split CUDA_VISIBLE_DEVICES across short/long ──
            gpu_list = (env_base.get("CUDA_VISIBLE_DEVICES")
                        or os.environ.get("CUDA_VISIBLE_DEVICES", "")).split(",")
            gpu_list = [g.strip() for g in gpu_list if g.strip()]
            if len(gpu_list) >= 2:
                env_short = {**env_base, "CUDA_VISIBLE_DEVICES": gpu_list[0]}
                env_long = {**env_base, "CUDA_VISIBLE_DEVICES": gpu_list[1]}
                print(f"[LSAT D{train_d}] PARALLEL short→GPU{gpu_list[0]} long→GPU{gpu_list[1]}")
            else:
                env_short = env_base
                env_long = env_base
                print(f"[LSAT D{train_d}] WARN: <2 GPUs visible, falling back to sequential")

            short_log = train_log_dir / f"D{train_d}_short.log"
            long_log = train_log_dir / f"D{train_d}_long.log"
            p_s, f_s = run_cmd_async(cmd_s, env_short, short_log)
            p_l, f_l = run_cmd_async(cmd_l, env_long, long_log)
            rc_s = wait_cmd_async(p_s, f_s)
            rc_l = wait_cmd_async(p_l, f_l)
            if rc_s != 0 or rc_l != 0:
                print(f"[LSAT D{train_d}] failed: short rc={rc_s} long rc={rc_l}")
                failed = True; break

            short_eff = _resolve_cl_ckpt(method, cur_ckpt, train_d, "short")
            long_eff = _resolve_cl_ckpt(method, cur_ckpt, train_d, "long")

            # ── Build TA-fused model (long + short) for testing ──
            fused_dir = cur_ckpt / "continual" / "lsat_fused" / f"stage{train_d}"
            fused_dir.mkdir(parents=True, exist_ok=True)
            rc_fuse = subprocess.run(
                [
                    "python", str(repo_root / "modules" / "lsat_ta.py"),
                    "--long_lora", str(long_eff / "lsat_long_lora.pt"),
                    "--short_lora", str(short_eff / "lsat_short_lora.pt"),
                    "--alpha", str(args.lsat_alpha),
                    "--base_model", args.base_model,
                    "--num_blocks", "5",
                    "--option", "kldiv",
                    "--lora_r", "8",
                    "--lora_alpha", "16",
                    "--lora_dropout", "0.05",
                    "--output_dir", str(fused_dir),
                ],
                env={**env_base, "PYTHONPATH": str(repo_root)}, cwd=str(repo_root), capture_output=True, text=True, check=False,
            )
            if rc_fuse.returncode != 0:
                print(f"[LSAT] TA fuse failed: {rc_fuse.stderr}")
                failed = True; break
            # Copy tokenizer/config files from short branch so test.py can load them
            for fname in os.listdir(str(short_eff)):
                src = os.path.join(str(short_eff), fname)
                if os.path.isfile(src) and not fname.startswith("model.") and fname != "pytorch_model.bin":
                    shutil.copy2(src, os.path.join(str(fused_dir), fname))

            test_ckpt = fused_dir
            prev_eff = short_eff
            prev_eff_long = long_eff

        elif method in ("sail_piw", "pisa"):
            _base = prev_eff if prev_eff else args.base_model
            # NEW: at D0 stage, override base_model with init_from_d0 (Pure-TIGER pretrained ckpt)
            # so pisa/sail_piw start from recsys-aware base instead of raw HF T5.
            if train_d == 0 and args.init_from_d0:
                _base = args.init_from_d0
            cmd = [a.format(base=_base) for a in base_cmd]
            if train_d > 0 and prev_eff:
                cmd.append(f"continual.teacher_prev_path={prev_eff}")

            train_log = train_log_dir / f"D{train_d}.log"
            rc = run_cmd(cmd, _make_train_env(env_base), train_log)
            if rc != 0:
                failed = True; break

            test_ckpt = _resolve_cl_ckpt(method, cur_ckpt, train_d)
            prev_eff = test_ckpt

        elif method == "peso":
            # PESO always starts from pretrained T5 base; LoRA state (A/B/A_matrices/
            # B_matrices) carries forward via lora_state.pt loaded through init_from.
            # This enables KL-divergence regularization against previous adapters.
            _base = args.base_model
            cmd = [a.format(base=_base) for a in base_cmd] + [
                "continual.num_blocks=4",
                "continual.lora_r=8",
                "continual.lora_alpha=16",
                "continual.lora_dropout=0.05",
                "continual.continual_loss_weight=1.0",
                "continual.peso_option=kldiv_latest",
            ]
            if train_d > 0 and prev_eff:
                cmd.append(f"model.t5_seq2seq.init_from={prev_eff}")
            elif train_d == 0 and args.init_from_d0:
                cmd.append(f"model.t5_seq2seq.init_from={args.init_from_d0}")
            train_log = train_log_dir / f"D{train_d}.log"
            rc = run_cmd(cmd, _make_train_env(env_base), train_log)
            if rc != 0:
                failed = True; break
            test_ckpt = _resolve_cl_ckpt(method, cur_ckpt, train_d)
            prev_eff = test_ckpt

        else:
            _base = prev_eff if prev_eff else args.base_model
            # NEW: at D0 stage, override base_model with init_from_d0 (Pure-TIGER pretrained ckpt)
            # so full-FT methods (pisa/sail_piw/replay/icl) start from recsys-aware base
            # instead of raw HF T5 (which has random codeword embeddings).
            if train_d == 0 and args.init_from_d0:
                _base = args.init_from_d0
            cmd = [a.format(base=_base) for a in base_cmd]
            train_log = train_log_dir / f"D{train_d}.log"
            rc = run_cmd(cmd, _make_train_env(env_base), train_log)
            if rc != 0:
                failed = True; break

            test_ckpt = cur_ckpt
            prev_eff = cur_ckpt

        if failed:
            append_jsonl(status_jsonl, {
                "created_at": utc_now(), "status": "failed",
                "label": label, "phase": f"train_D{train_d}",
            })
            break

        group_dir = Path(args.data_root) / f"D{test_d}" / "groups" / args.dataset
        group_files = sorted(glob.glob(str(group_dir / "*.csv")))
        if not group_files:
            append_jsonl(status_jsonl, {
                "created_at": utc_now(), "status": "warn",
                "label": label, "warning": f"no group files in {group_dir}",
            })

        # PARALLEL eval: split available GPUs to test each group concurrently
        _gpu_list_env = (env_base.get("CUDA_VISIBLE_DEVICES") or os.environ.get("CUDA_VISIBLE_DEVICES", "0")).split(",")
        _gpu_list = [g.strip() for g in _gpu_list_env if g.strip()]
        _n_gpu = max(1, len(_gpu_list))
        for _chunk_start in range(0, len(group_files), _n_gpu):
            _chunk = group_files[_chunk_start:_chunk_start + _n_gpu]
            _procs = []
            for _i, group_file in enumerate(_chunk):
                group_name = Path(group_file).stem
                test_log = test_log_dir / f"{run_tag}_trainD{train_d}_testD{test_d}_{group_name}.log"
                per_sample_jsonl = per_sample_root / label / f"trainD{train_d}_testD{test_d}_{group_name}.jsonl"

                cmd_test = [
                    "python", "test.py",
                    f"config={config_file}",
                    "model.type=t5_seq2seq",
                    "global.gpu_id=0",
                    f"model.ckpt_path={test_ckpt}",
                    f"model.tokenizer_path={test_ckpt}",
                    f"model.base_model={args.base_model}",
                    f"dataset.name={args.dataset}",
                    f"dataset.data_path={args.amazon_root}",
                    f"dataset.train_file={args.data_root}/D{train_d}/{args.dataset}_5_{args.time_range}.csv",
                    f"dataset.valid_file={args.data_root}/D{train_d}/{args.dataset}_5_{args.time_range}.csv",
                    f"dataset.test_file={group_file}",
                    f"dataset.index_file={args.index_file}",
                    f"test.batch_size={args.test_batch_size}",
                    f"test.num_beams={args.num_beams}",
                    f"test.max_new_tokens={args.max_new_tokens}",
                    "test.filter_items=true",
                    "test.log_pkm_heatmap=false",
                    f"test.per_sample_jsonl={per_sample_jsonl}",
                ]
                _gpu_str = _gpu_list[_i % _n_gpu]
                _env_g = {**env_base, "CUDA_VISIBLE_DEVICES": _gpu_str}
                _p, _f = run_cmd_async(cmd_test, _env_g, test_log)
                _procs.append((_p, _f, group_name))
            print(f"[PARALLEL test] D{train_d}→D{test_d} chunk {_chunk_start//_n_gpu+1}: {len(_chunk)} groups on GPUs {_gpu_list[:len(_chunk)]}")
            for _p, _f, group_name in _procs:
                rc2 = wait_cmd_async(_p, _f)
                if rc2 != 0:
                    failed = True
                    append_jsonl(status_jsonl, {
                        "created_at": utc_now(), "status": "failed",
                        "label": label, "phase": f"test_{group_name}_D{train_d}→D{test_d}", "returncode": rc2,
                    })
            if failed:
                break

        if failed:
            break

        if prev_ckpt:
            try:
                subprocess.run(["rm", "-rf", str(prev_ckpt)], check=False)
                print(f"[cleanup] deleted {prev_ckpt}")
            except Exception as e:
                print(f"[cleanup] warning: {e}")
        prev_ckpt = cur_ckpt

    if not failed:
        out = subprocess.run(
            [
                "python", str(repo_root / "docs" / "write_result_jsonl.py"),
                "--params_json", str(params_json),
                "--run_tag", run_tag,
                "--test_log_glob", str(test_log_dir / f"{run_tag}_trainD*_testD*_*.log"),
            ],
            env=env_base, capture_output=True, text=True, check=False,
        )
        summary_entry = {
            "created_at": utc_now(),
            "label": label,
            "combo": combo,
            "run_tag": run_tag,
            "per_sample_root": str(per_sample_root / label),
        }
        if out.returncode == 0 and out.stdout.strip().startswith("{"):
            summary_entry["metrics"] = json.loads(out.stdout)
        append_jsonl(result_jsonl, summary_entry)
        append_jsonl(status_jsonl, {"created_at": utc_now(), "status": "done", "label": label})
        print(f"[done] {label}")
        if prev_ckpt:
            try:
                subprocess.run(["rm", "-rf", str(prev_ckpt)], check=False)
            except Exception:
                pass
    else:
        # PATCHED: do NOT rm -rf run_ckpt_root on failure
        # (previously destroyed completed stage ckpts when killing mid-training)
        pass


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]

    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=os.environ.get("DATASET", "Toys_and_Games"))
    ap.add_argument("--data_root", default=os.environ.get("DATA_ROOT", str(repo_root / "data")))
    ap.add_argument("--amazon_root", default=os.environ.get("AMAZON_ROOT", str(repo_root / "data")))
    ap.add_argument("--base_model", default=os.environ.get("BASE_MODEL", "google-t5/t5-small"))
    ap.add_argument("--time_range", default=os.environ.get("TIME_RANGE", "2016-10-2018-11"))
    ap.add_argument("--index_file", default=os.environ.get("INDEX_FILE", ".TIGER-index.json"))
    ap.add_argument("--config_file", default=str(repo_root / "configs" / "train_t5_pkm_warmup.yaml"))

    ap.add_argument("--epochs", type=int, default=int(os.environ.get("EPOCHS", "50")))
    ap.add_argument("--lr", type=float, default=float(os.environ.get("LR", "1e-3")))
    ap.add_argument("--batch_size", type=int, default=int(os.environ.get("BATCH_SIZE", "512")))
    ap.add_argument("--wd", type=float, default=float(os.environ.get("WD", "0.001")))
    ap.add_argument("--model_max_length", type=int, default=int(os.environ.get("MODEL_MAX_LENGTH", "512")))
    ap.add_argument("--max_new_tokens", type=int, default=int(os.environ.get("MAX_NEW_TOKENS", "10")))
    ap.add_argument("--num_beams", type=int, default=int(os.environ.get("NUM_BEAMS", "20")))
    ap.add_argument("--test_batch_size", type=int, default=int(os.environ.get("TEST_BATCH_SIZE", "8")))

    # PKM fixed hyperparams (used only when pk=True)
    ap.add_argument("--pk_decoder_layers", default=os.environ.get("PK_DECODER_LAYERS", "3"))
    ap.add_argument("--pk_n_keys", type=int, default=int(os.environ.get("PK_N_KEYS", "128")))
    ap.add_argument("--pk_topk", type=int, default=int(os.environ.get("PK_TOPK", "32")))
    ap.add_argument("--pk_k_dim", type=int, default=int(os.environ.get("PK_K_DIM", "512")))

    # ckpt stored in $PWD/ckpt (not /tmp), deleted after use
    ap.add_argument("--ckpt_root", default=os.environ.get("CKPT_ROOT", str(Path.cwd() / "ckpt")))

    ap.add_argument("--result_jsonl", default=None)
    ap.add_argument("--num_workers", type=int, default=1)
    ap.add_argument("--worker_id", type=int, default=0)
    ap.add_argument("--master_port_base", type=int, default=int(os.environ.get("MASTER_PORT_BASE", "2500")))
    ap.add_argument("--ft_lr", type=float, default=None, help="Learning rate for D1+ (default: same as --lr)")
    ap.add_argument("--ft_epochs", type=int, default=None, help="Epochs for D1+ (default: same as --epochs)")
    ap.add_argument("--labels", default=None, help="Comma-separated labels to run (default: all)")
    ap.add_argument("--start_stage", type=int, default=0,
                    help="Skip stages 0..N-1; assume ckpt at <ckpt_root>/D{N-1} is ready as init.")
    ap.add_argument("--init_from_d0", default=None,
                    help="Override init_from for stage D0 (e.g., Pure-TIGER pretrained ckpt). "
                         "Applies to PESO + LSAT short branch + LSAT long branch D0.")
    ap.add_argument("--lsat_alpha", type=float, default=0.5,
                    help="TA fusion alpha for LSAT (0.0=all-short, 1.0=all-long)")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--resume", action="store_true", help="Skip combos already in result_jsonl")
    args = ap.parse_args()

    if args.result_jsonl is None:
        ft_tag = ""
        if args.ft_lr is not None or args.ft_epochs is not None:
            ft_lr = args.ft_lr if args.ft_lr is not None else args.lr
            ft_ep = args.ft_epochs if args.ft_epochs is not None else args.epochs
            ft_tag = f"_ftlr{ft_lr}_ftep{ft_ep}"
        args.result_jsonl = f"./log/{args.dataset}/delta_set_sweep{ft_tag}/result.jsonl"
    result_jsonl = Path(args.result_jsonl)
    status_jsonl = result_jsonl.with_name("status.jsonl")
    per_sample_root = result_jsonl.parent / "per_sample"

    seen_labels = load_seen(result_jsonl) if args.resume else set()

    env_base = dict(os.environ)
    env_base["WANDB_MODE"] = "disabled"
    env_base["WANDB_DISABLED"] = "true"
    env_base["TRANSFORMERS_NO_TF"] = "1"
    env_base["USE_TF"] = "0"

    combos_for_worker = [
        c for i, c in enumerate(_DELTA_COMBOS)
        if i % args.num_workers == args.worker_id
    ]

    # CL combos: also distributed by worker_id
    cl_labels = list(_CL_COMBOS.keys())
    for i, label in enumerate(cl_labels):
        if i % args.num_workers == args.worker_id:
            cl_combo = dict(_CL_COMBOS[label])
            cl_combo["label"] = label
            combos_for_worker.append(cl_combo)

    for combo in combos_for_worker:
        label = combo["label"]

        # Filter by --labels if specified
        if args.labels and label not in args.labels.split(","):
            continue

        if label in seen_labels:
            print(f"[skip] {label} already in result_jsonl")
            continue

        # ── CL method: delegate to separate handler ──
        if "method" in combo:
            _run_cl_combo(args, combo, label, env_base, repo_root,
                          result_jsonl, status_jsonl, per_sample_root)
            continue

        train_h = int(combo["train_h"])
        test_h = int(combo["test_h"])
        pk = bool(combo["pk"])

        ft_lr = args.ft_lr if args.ft_lr is not None else args.lr
        ft_ep = args.ft_epochs if args.ft_epochs is not None else args.epochs
        run_tag = f"delta_{label}_ep{args.epochs}_lr{args.lr}_ftlr{ft_lr}_ftep{ft_ep}_bs{args.batch_size}"
        run_ckpt_root = Path(args.ckpt_root) / args.dataset / "delta_set" / run_tag
        run_log_root = repo_root / "log" / args.dataset / "delta_set_sweep" / run_tag
        train_log_dir = run_log_root / "train"
        test_log_dir = run_log_root / "test"
        train_log_dir.mkdir(parents=True, exist_ok=True)
        test_log_dir.mkdir(parents=True, exist_ok=True)

        # Write params.json (required by write_result_jsonl.py)
        routing = combo.get("routing", {})
        params_json = run_log_root / "params.json"
        run_log_root.mkdir(parents=True, exist_ok=True)
        params_json.write_text(json.dumps({
            "dataset": args.dataset,
            "label": label,
            "run_tag": run_tag,
            "train_max_his_len": train_h,
            "test_max_his_len": test_h,
            "pk_is_enabled": pk,
            "routing": routing,
            "train.learning_rate": args.lr,
            "train.batch_size": args.batch_size,
            "train.epochs": args.epochs,
        }, ensure_ascii=False, indent=2))

        append_jsonl(status_jsonl, {
            "created_at": utc_now(), "status": "start",
            "label": label, "combo": combo, "run_tag": run_tag,
        })

        if args.dry_run:
            print(f"[dry_run] would run: {run_tag}")
            continue

        # Fixed PKM overrides
        pk_overrides = [
            f"pkm.t5_seq2seq.pk_is_enabled={'true' if pk else 'false'}",
            f"pkm.t5_seq2seq.pk_encoder_layers=",
            f"pkm.t5_seq2seq.pk_decoder_layers={args.pk_decoder_layers if pk else ''}",
            f"pkm.t5_seq2seq.pk_mem_n_keys={args.pk_n_keys}",
            f"pkm.t5_seq2seq.pk_topk={args.pk_topk}",
            f"pkm.t5_seq2seq.pk_mem_k_dim={args.pk_k_dim}",
            "pkm.t5_seq2seq.pk_warmup_epochs=0",
        ]

        # Per-combo PKM extras (e.g., pk_mem_gated)
        pk_extra = combo.get("pk_extra", {})
        for k, v in pk_extra.items():
            pk_overrides.append(f"pkm.t5_seq2seq.{k}={str(v).lower() if isinstance(v, bool) else v}")

        # Routing overrides
        routing_overrides = []
        if routing.get("enabled", False):
            routing_overrides = [
                "routing.enabled=true",
                f"routing.early_layers=[{','.join(str(x) for x in routing.get('early_layers', [3]))}]",
                f"routing.recent_history_len={routing.get('recent_history_len', 2)}",
                f"routing.gate_l1_weight={routing.get('gate_l1_weight', 0.0)}",
                f"routing.aux_loss_weight={routing.get('aux_loss_weight', 0.0)}",
            ]
        else:
            routing_overrides = ["routing.enabled=false"]
            aux_w = routing.get("aux_loss_weight", 0.0)
            if float(aux_w) > 0:
                routing_overrides.append(f"routing.aux_loss_weight={aux_w}")
                el = routing.get("early_layers", [3])
                routing_overrides.append("routing.early_layers=[{}]".format(",".join(str(x) for x in el)))

        failed = False
        prev_ckpt = None

        for train_d in range(4):  # D0, D1, D2, D3
            test_d = train_d + 1

            cur_ckpt = run_ckpt_root / f"D{train_d}"
            cur_ckpt.mkdir(parents=True, exist_ok=True)

            # ── Train ──
            train_log = train_log_dir / f"{run_tag}_trainD{train_d}.log"
            port = args.master_port_base + args.worker_id * 100 + train_d
            cmd_train = [
                "torchrun", "--nproc_per_node=1", f"--master_port={port}",
                "train.py",
                f"config={args.config_file}",
                "strategy=t5_seq2seq",
                f"model.t5_seq2seq.base_model={args.base_model}",
                f"train.output_dir={cur_ckpt}",
                f"train.logging_dir={run_log_root / f'D{train_d}' / 'runs'}",
                f"dataset.data_path={args.amazon_root}",
                f"dataset.name={args.dataset}",
                f"dataset.train_file={args.data_root}/D{train_d}/{args.dataset}_5_{args.time_range}.csv",
                f"dataset.valid_file={args.data_root}/D{train_d}/{args.dataset}_5_{args.time_range}.csv",
                f"dataset.test_file={args.data_root}/D{train_d}/{args.dataset}_5_{args.time_range}.csv",
                f"dataset.index_file={args.index_file}",
                f"dataset.train_max_his_len={train_h}",
                f"train.batch_size={args.batch_size}",
                f"train.learning_rate={ft_lr if train_d > 0 else args.lr}",
                f"train.epochs={ft_ep if train_d > 0 else args.epochs}",
                f"train.weight_decay={args.wd}",
                "train.logging_step=1",
                "train.save_and_eval_strategy=steps",
            "train.save_and_eval_steps=999999999",
                f"train.model_max_length={args.model_max_length}",
            ] + pk_overrides + routing_overrides
            # Continual learning: D1+ loads from previous period checkpoint
            if prev_ckpt:
                cmd_train.append(f"model.t5_seq2seq.init_from={prev_ckpt}")

            rc = run_cmd(cmd_train, env_base, train_log)
            if rc != 0:
                failed = True
                append_jsonl(status_jsonl, {
                    "created_at": utc_now(), "status": "failed",
                    "label": label, "phase": f"train_D{train_d}", "returncode": rc,
                })
                break

            # ── Test on each group file ──
            group_dir = Path(args.data_root) / f"D{test_d}" / "groups" / args.dataset
            group_files = sorted(glob.glob(str(group_dir / "*.csv")))
            if not group_files:
                append_jsonl(status_jsonl, {
                    "created_at": utc_now(), "status": "warn",
                    "label": label, "warning": f"no group files in {group_dir}",
                })

            for group_file in group_files:
                group_name = Path(group_file).stem
                test_log = test_log_dir / f"{run_tag}_trainD{train_d}_testD{test_d}_{group_name}.log"

                # per-sample JSONL path
                per_sample_jsonl = per_sample_root / label / f"trainD{train_d}_testD{test_d}_{group_name}.jsonl"

                cmd_test = [
                    "python", "test.py",
                    f"config={args.config_file}",
                    "model.type=t5_seq2seq",
                    "global.gpu_id=0",
                    f"model.ckpt_path={cur_ckpt}",
                    f"model.tokenizer_path={cur_ckpt}",
                    f"model.base_model={args.base_model}",
                    f"dataset.name={args.dataset}",
                    f"dataset.data_path={args.amazon_root}",
                    f"dataset.train_file={args.data_root}/D{train_d}/{args.dataset}_5_{args.time_range}.csv",
                    f"dataset.valid_file={args.data_root}/D{train_d}/{args.dataset}_5_{args.time_range}.csv",
                    f"dataset.test_file={group_file}",
                    f"dataset.index_file={args.index_file}",
                    f"dataset.test_max_his_len={test_h}",
                    f"test.batch_size={args.test_batch_size}",
                    f"test.num_beams={args.num_beams}",
                    f"test.max_new_tokens={args.max_new_tokens}",
                    "test.filter_items=true",
                    "test.log_pkm_heatmap=false",
                    f"test.per_sample_jsonl={per_sample_jsonl}",
                ] + pk_overrides + routing_overrides

                rc2 = run_cmd(cmd_test, env_base, test_log)
                if rc2 != 0:
                    failed = True
                    append_jsonl(status_jsonl, {
                        "created_at": utc_now(), "status": "failed",
                        "label": label, "phase": f"test_{group_name}_D{train_d}→D{test_d}", "returncode": rc2,
                    })
                    break

            if failed:
                break

            # ── Delete PREVIOUS period's checkpoint (no longer needed) ──
            if prev_ckpt:
                try:
                    subprocess.run(["rm", "-rf", str(prev_ckpt)], check=False)
                    print(f"[cleanup] deleted {prev_ckpt}")
                except Exception as e:
                    print(f"[cleanup] warning: {e}")
            prev_ckpt = cur_ckpt

        # If all periods done, collect aggregate metrics and write to result_jsonl
        if not failed:
            out = subprocess.run(
                [
                    "python", str(repo_root / "docs" / "write_result_jsonl.py"),
                    "--params_json", str(params_json),
                    "--run_tag", run_tag,
                    "--test_log_glob", str(test_log_dir / f"{run_tag}_trainD*_testD*_*.log"),
                ],
                env=env_base, capture_output=True, text=True, check=False,
            )

            # Write a summary entry even if write_result_jsonl fails
            summary_entry = {
                "created_at": utc_now(),
                "label": label,
                "combo": combo,
                "run_tag": run_tag,
                "per_sample_root": str(per_sample_root / label),
            }
            if out.returncode == 0 and out.stdout.strip().startswith("{"):
                summary_entry["metrics"] = json.loads(out.stdout)
            append_jsonl(result_jsonl, summary_entry)
            append_jsonl(status_jsonl, {
                "created_at": utc_now(), "status": "done", "label": label,
            })
            print(f"[done] {label}")
            # Clean up last period checkpoint
            if prev_ckpt:
                try:
                    subprocess.run(["rm", "-rf", str(prev_ckpt)], check=False)
                except Exception:
                    pass
        else:
            # PATCHED: do NOT rm -rf run_ckpt_root on failure
            pass

    print("Sweep complete.")


if __name__ == "__main__":
    main()
