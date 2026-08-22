import argparse
import glob
import json
import os
import sys
from contextlib import contextmanager
from typing import Any, List, Optional, Tuple
import types
import importlib.util

# ------------------------------------------------------------------
# Lightweight sklearn stub: prevents transformers.generation from
# importing real sklearn C extensions causing TLS errors at exit.
# ------------------------------------------------------------------
if "sklearn" not in sys.modules:
    sklearn_stub = types.ModuleType("sklearn")
    metrics_stub = types.ModuleType("sklearn.metrics")

    def _stub_func(*args, **kwargs):
        return None

    metrics_stub.roc_curve = _stub_func
    metrics_stub.f1_score = _stub_func
    metrics_stub.matthews_corrcoef = _stub_func
    metrics_stub.precision_recall_fscore_support = _stub_func
    metrics_stub.accuracy_score = _stub_func
    metrics_stub.mean_squared_error = _stub_func
    metrics_stub.mean_absolute_error = _stub_func

    sklearn_stub.metrics = metrics_stub

    sklearn_stub.__spec__ = importlib.util.spec_from_loader("sklearn", loader=None)
    metrics_stub.__spec__ = importlib.util.spec_from_loader("sklearn.metrics", loader=None)

    sys.modules["sklearn"] = sklearn_stub
    sys.modules["sklearn.metrics"] = metrics_stub

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import T5Config, T5ForConditionalGeneration, T5Tokenizer

from collator import TestCollator
from evaluate import get_topk_results
from generation_trie import Trie
from models.decoder_only import DecoderOnlyForCausalLM
from models.routed_t5 import enable_cross_attention_routing, routing_context
from pkm.memory import HashingMemory
from pkm.context import PKMContext
from pkm.monitor import PKMMonitor
from torch.utils.tensorboard import SummaryWriter
import matplotlib.pyplot as plt

from utils import (
    computeTopNAccuracy,
    load_test_dataset,
    prefix_allowed_tokens_fn,
    print_results,
    set_seed,
)


@contextmanager
def _nullctx():
    yield


def _parse_config_and_overrides(argv: List[str]) -> Tuple[Optional[str], List[str]]:
    config_path: Optional[str] = None
    dotlist: List[str] = []

    for a in argv:
        if a in {"-h", "--help"}:
            print(
                "Usage examples:\n"
                "  python test.py config=path.yaml model.type=decoder_only model.ckpt_path=... \n"
                "  python test.py config=path.yaml dataset.data_path=... dataset.name=... test.filter_items=true\n"
                "\n"
                "Supported forms:\n"
                "  config=path.yaml\n"
                "  key=value (OmegaConf dotlist; supports nested keys like model.ckpt_path)\n"
                "\n"
                "NOT supported:\n"
                "  --ckpt_path ... / --gpu_id ... (legacy flags removed)\n"
            )
            raise SystemExit(0)

        if a.startswith("config="):
            config_path = a.split("=", 1)[1].strip()
            continue

        if a.startswith("--"):
            raise ValueError(
                f"Legacy flag '{a}' is not supported. "
                "Use dotlist 'key=value' overrides, e.g. model.ckpt_path=... global.gpu_id=0"
            )

        if "=" not in a:
            raise ValueError(f"Unrecognized argument: {a}. Expected key=value or config=...")

        k, v = a.split("=", 1)
        k = k.strip()
        if k == "config":
            config_path = v.strip()
        else:
            if k.startswith("+"):
                k = k[1:]
            dotlist.append(f"{k}={v.strip()}")

    return config_path, dotlist


def _apply_test_defaults(cfg):
    from omegaconf import OmegaConf  # type: ignore

    defaults = OmegaConf.create(
        {
            "global": {"seed": 42, "gpu_id": 0},
            "model": {
                "type": "t5_seq2seq",
                "ckpt_path": "",
                "base_model": "",
                "tokenizer_path": "",
            },
            "dataset": {
                "data_path": "",
                "name": "",
                "index_file": "_index.json",
                "train_file": None,
                "valid_file": None,
                "test_file": None,
                "test_max_his_len": -1,
                "train_max_his_len": -1,
            },
            "test": {
                "task": "seqrec",
                "batch_size": 2,
                "num_beams": 20,
                "max_new_tokens": 10,
                "sample_num": -1,
                "filter_items": False,
                "per_sample_jsonl": "",  # if non-empty, write per-sample hit results here
            },
            "pkm": {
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
                }
            },
            "routing": {
                "enabled": False,
                "early_layers": [3],
                "recent_history_len": 2,
            },
        }
    )
    return OmegaConf.merge(defaults, cfg)


def _parse_int_list(v: Any) -> List[int]:
    if v is None:
        return []
    # OmegaConf ListConfig is not a Python list subclass, handle it
    if hasattr(v, '__iter__') and not isinstance(v, str):
        return [int(x) for x in v]
    s = str(v).strip()
    if not s:
        return []
    parts = [p.strip() for p in s.split(",")]
    out: List[int] = []
    for p in parts:
        if not p:
            continue
        out.append(int(p))
    return out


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


def _load_t5_model_for_test(cfg, tokenizer: T5Tokenizer, device: torch.device) -> T5ForConditionalGeneration:
    ckpt_path = str(cfg.model.ckpt_path).strip()
    if not ckpt_path:
        raise ValueError("Missing model.ckpt_path for t5_seq2seq test")

    config = T5Config.from_pretrained(ckpt_path)
    model = T5ForConditionalGeneration(config)

    if len(tokenizer) != int(model.config.vocab_size):
        model.resize_token_embeddings(len(tokenizer))

    _inject_pkm_into_t5_seq2seq(model, cfg)

    safetensors_path = os.path.join(ckpt_path, "model.safetensors")
    index_path = os.path.join(ckpt_path, "model.safetensors.index.json")
    weights_path = os.path.join(ckpt_path, "pytorch_model.bin")
    if os.path.isfile(safetensors_path):
        from safetensors.torch import load_file
        state_dict = load_file(safetensors_path, device="cpu")
    elif os.path.isfile(index_path):
        from safetensors.torch import load_file
        with open(index_path, encoding="utf-8") as f:
            weight_map = json.load(f).get("weight_map", {})
        state_dict = {}
        for shard in sorted(set(weight_map.values())):
            state_dict.update(load_file(os.path.join(ckpt_path, shard), device="cpu"))
    elif os.path.isfile(weights_path):
        state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
    else:
        raise FileNotFoundError(
            f"Cannot find model.safetensors or pytorch_model.bin in '{ckpt_path}'."
        )
    # safetensors omits tied weights; fill them from shared.weight
    _TIED = ["encoder.embed_tokens.weight", "decoder.embed_tokens.weight", "lm_head.weight"]
    if "shared.weight" in state_dict:
        for k in _TIED:
            if k not in state_dict:
                state_dict[k] = state_dict["shared.weight"]
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    # _aux_head is a training-only module; its weights are expected in
    # checkpoints trained with aux_loss but not needed at test time.
    unexpected = [k for k in unexpected if not k.startswith("_aux_head.")]
    if unexpected:
        raise RuntimeError(f"Unexpected keys in state_dict: {unexpected}")

    model.to(device)
    model.eval()
    return model


def _resolve_ckpt_path_for_model(ckpt_path: str) -> str:
    root = os.path.abspath(ckpt_path)
    if os.path.isfile(os.path.join(root, "model.safetensors")) or os.path.isfile(os.path.join(root, "pytorch_model.bin")):
        return root
    pattern = os.path.join(root, "checkpoint-*")
    subdirs = glob.glob(pattern)
    if not subdirs:
        return root
    def sort_key(p):
        base = os.path.basename(p)
        if base.startswith("checkpoint-"):
            try:
                return int(base.split("-")[1])
            except (IndexError, ValueError):
                return 0
        return 0
    latest = max(subdirs, key=sort_key)
    if os.path.isfile(os.path.join(latest, "model.safetensors")) or os.path.isfile(os.path.join(latest, "pytorch_model.bin")):
        return latest
    return root


def _load_tokenizer_for_test(cfg) -> T5Tokenizer:
    tokenizer_path = str(cfg.model.tokenizer_path or "").strip()
    ckpt_path = str(cfg.model.ckpt_path or "").strip()
    base_model = str(cfg.model.base_model or "").strip()

    source = tokenizer_path or ckpt_path or base_model
    if not source:
        raise ValueError(
            "Missing tokenizer source. Provide one of: "
            "model.tokenizer_path, model.ckpt_path, model.base_model"
        )


    # Keep truncation/length consistent with training when available.
    tokenizer_kwargs = {}
    if hasattr(cfg, "train") and hasattr(cfg.train, "model_max_length") and cfg.train.model_max_length is not None:
        tokenizer_kwargs["model_max_length"] = int(cfg.train.model_max_length)

    tokenizer = T5Tokenizer.from_pretrained(source, **tokenizer_kwargs)
    return tokenizer


def _load_cfg_from_cli(argv: List[str]):
    from omegaconf import OmegaConf  # type: ignore

    config_path, dotlist = _parse_config_and_overrides(argv)

    base = OmegaConf.create({})
    if config_path:
        path = os.path.expandvars(os.path.expanduser(config_path))
        base = OmegaConf.load(path)

    cli = OmegaConf.from_dotlist(dotlist) if dotlist else OmegaConf.create({})
    merged = OmegaConf.merge(base, cli)
    merged = _apply_test_defaults(merged)
    return merged


def test(cfg):
    from omegaconf import OmegaConf  # type: ignore

    set_seed(int(cfg["global"].seed))
    print(OmegaConf.to_yaml(cfg, resolve=True))

    device = torch.device("cuda", int(cfg["global"].gpu_id))
    tokenizer = _load_tokenizer_for_test(cfg)

    model_type = str(cfg.model.type)
    ckpt_path = str(cfg.model.ckpt_path)

    test_data = load_test_dataset(cfg)
    all_items = test_data.get_all_items()

    if model_type in ("t5_seq2seq", "t5"):
        model = _load_t5_model_for_test(cfg, tokenizer, device)

        # Cross-attention routing
        routing_cfg = cfg.get("routing", {})
        if routing_cfg.get("enabled", False):
            early_layers = set(int(x) for x in (routing_cfg.get("early_layers") or [3]))
            enable_cross_attention_routing(model, early_layers=early_layers)
            print(f"[routing] enabled — early_layers={sorted(early_layers)}")

        candidate_trie = Trie(
            [[tokenizer.pad_token_id] + tokenizer.encode(candidate) for candidate in all_items]
        )
        prefix_allowed_tokens = prefix_allowed_tokens_fn(candidate_trie)

    elif model_type == "decoder_only":
        tokenizer.padding_side = "left"
        model = DecoderOnlyForCausalLM.from_pretrained(
            ckpt_path,
            low_cpu_mem_usage=True,
        ).to(device)
        candidate_trie = Trie([tokenizer.encode(candidate) for candidate in all_items])
        prefix_allowed_tokens = None

    else:
        raise ValueError(f"Unknown model.type: {model_type}")

    collator = TestCollator(cfg, tokenizer)

    test_loader = DataLoader(
        test_data,
        batch_size=int(cfg.test.batch_size),
        collate_fn=collator,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
    )

    print("data num:", len(test_data))
    model.eval()


    # Initialize PKM Monitor
    PKMMonitor.init(device=device)

    log_pkm_heatmap = bool(getattr(cfg.test, "log_pkm_heatmap", True))

    writer = None
    test_log_dir = None
    if log_pkm_heatmap:
        test_logging_dir = getattr(cfg.test, "logging_dir", None)
        if test_logging_dir:
            test_log_dir = os.path.expandvars(os.path.expanduser(str(test_logging_dir)))
        else:
            test_run_name = f"test_{os.path.basename(str(cfg.model.ckpt_path))}"
            test_log_dir = os.path.join("runs", "test", test_run_name)

        os.makedirs(test_log_dir, exist_ok=True)
        writer = SummaryWriter(log_dir=test_log_dir)
        print(f"Test logs will be saved to {test_log_dir}")

    with torch.no_grad():
        all_pred_list = []
        all_gold_list = []

        for _, batch in enumerate(tqdm(test_loader)):
            inputs = batch[0].to(device)
            targets = batch[1]

            # Set Group IDs for PKM Monitoring
            if "group_ids" in inputs:
                PKMContext.set_group_ids(inputs["group_ids"])

            if model_type in ("t5_seq2seq", "t5"):
                # Activate routing context for generate() if split positions exist
                split_pos = inputs.get("history_split_pos", None)
                ctx_mgr = (routing_context(model, inputs["attention_mask"], split_pos)
                           if split_pos is not None else _nullctx())

                with ctx_mgr:
                    output = model.generate(
                        input_ids=inputs["input_ids"],
                        attention_mask=inputs["attention_mask"],
                        max_new_tokens=int(cfg.test.max_new_tokens),
                        prefix_allowed_tokens_fn=prefix_allowed_tokens,
                        num_beams=int(cfg.test.num_beams),
                        num_return_sequences=int(cfg.test.num_beams),
                        output_scores=True,
                        return_dict_in_generate=True,
                        early_stopping=True,
                    )
                output_ids = output["sequences"]
                scores = output["sequences_scores"]
                decoded = tokenizer.batch_decode(output_ids, skip_special_tokens=True)

            else:
                context_len = int(inputs["input_ids"].shape[1])

                def _prefix_allowed_tokens(batch_id, sentence):
                    sentence = sentence.tolist()
                    return candidate_trie.get(sentence[context_len:])

                output = model.generate(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    max_new_tokens=int(cfg.test.max_new_tokens),
                    prefix_allowed_tokens_fn=_prefix_allowed_tokens,
                    num_beams=int(cfg.test.num_beams),
                    num_return_sequences=int(cfg.test.num_beams),
                    output_scores=True,
                    return_dict_in_generate=True,
                    early_stopping=True,
                )

                output_ids = output["sequences"]
                scores = output["sequences_scores"]
                suffix_ids = output_ids[:, context_len:]
                decoded = tokenizer.batch_decode(suffix_ids, skip_special_tokens=True)

            topk_res = get_topk_results(
                decoded,
                scores,
                targets,
                int(cfg.test.num_beams),
                all_items=all_items if bool(cfg.test.filter_items) else None,
            )
            all_pred_list.extend(topk_res)
            all_gold_list.extend(targets)

        if log_pkm_heatmap and writer is not None:
            data = PKMMonitor.get_and_reset()
            if data is not None:
                try:
                    fig = PKMMonitor.plot_heatmap(data)
                    writer.add_figure("PKM/Test_Activation", fig, global_step=0)
                    plt.close(fig)
                    print("Logged PKM Activation Heatmap to TensorBoard")
                except Exception as e:
                    print(f"Failed to plot heatmap: {e}")
            writer.close()
        else:
            PKMMonitor.reset()

        test_results = computeTopNAccuracy(all_gold_list, all_pred_list, topN=[5, 10, 20])
        print("=== End ===")
        print_results(None, None, test_results)

        # Optional per-sample JSONL output (for delta-set analysis)
        per_sample_jsonl = str(getattr(cfg.test, "per_sample_jsonl", "") or "").strip()
        if per_sample_jsonl:
            import json as _json
            from pathlib import Path as _Path
            _Path(per_sample_jsonl).parent.mkdir(parents=True, exist_ok=True)
            topN_ks = [5, 10, 20]
            with open(per_sample_jsonl, "w") as _f:
                for _i, (_gold, _preds) in enumerate(zip(all_gold_list, all_pred_list)):
                    _hits = {f"hit@{k}": any(p in _gold for p in _preds[:k]) for k in topN_ks}
                    _meta = test_data.inter_data[_i] if _i < len(test_data.inter_data) else {}
                    _f.write(_json.dumps({
                        "row_idx": _i,
                        "gold": _gold,
                        "preds_top5": _preds[:5],
                        "preds_top10": _preds[:10],
                        "preds_top20": _preds[:20],
                        **_hits,
                        "group_id": _meta.get("group_id", -1),
                        "target_title": _meta.get("target_title", ""),
                        "history_titles": _meta.get("history_titles", []),
                    }, ensure_ascii=False) + "\n")
            print(f"Per-sample predictions written to {per_sample_jsonl}")

        # Optional structured results JSON output
        results_file = str(getattr(cfg.test, "results_file", "") or "").strip()
        if results_file:
            metrics = {
                "ndcg@5": float(test_results[2][0]),
                "ndcg@10": float(test_results[2][1]),
                "ndcg@20": float(test_results[2][2]),
                "hit@5": float(test_results[0][0]),
                "hit@10": float(test_results[0][1]),
                "hit@20": float(test_results[0][2]),
            }
            output_json = {
                "continual_method": getattr(cfg.model, "continual_method", "pure"),
                "metrics": metrics,
                "num_samples": len(all_gold_list),
            }
            results_dir = os.path.dirname(results_file)
            if results_dir:
                os.makedirs(results_dir, exist_ok=True)
            with open(results_file, "w", encoding="utf-8") as f:
                json.dump(output_json, f, ensure_ascii=True, indent=2)
            print(f"[test] metrics saved to: {results_file}")

    # st_warm = time.time()
    # # warm performance
    # test_data = load_test_warm_dataset(args)
    # collator = TestCollator(args, tokenizer)
    
    # all_items = test_data.warm_items
    # candidate_trie = Trie([[0] + tokenizer.encode(candidate) for candidate in all_items])
    # prefix_allowed_tokens = prefix_allowed_tokens_fn(candidate_trie)

    # test_loader = DataLoader(test_data, batch_size=args.test_batch_size, collate_fn=collator,
    #                         shuffle=False, num_workers=0, pin_memory=True)
    
    # with torch.no_grad(): 
    #     for prompt_id in prompt_ids:
    #         # test_loader.dataset.set_prompt(prompt_id)
    #         total = 0
    #         all_pred_list = []
    #         all_gold_list = []
    #         for step, batch in enumerate(tqdm(test_loader)):
    #             inputs = batch[0].to(device)
    #             targets = batch[1]
    #             total += len(targets)
    #             output = model.generate(
    #                 input_ids=inputs["input_ids"],
    #                 attention_mask=inputs["attention_mask"],
    #                 max_new_tokens=args.max_new_token, #10
    #                 prefix_allowed_tokens_fn=prefix_allowed_tokens,
    #                 num_beams=args.num_beams,
    #                 num_return_sequences=args.num_beams,
    #                 output_scores=True,
    #                 return_dict_in_generate=True,
    #                 early_stopping=True,
    #             )
                
    #             output_ids = output["sequences"]
    #             scores = output["sequences_scores"]

    #             output = tokenizer.batch_decode(
    #                 output_ids, skip_special_tokens=True
    #             )

    #             topk_res = get_topk_results(output,scores,targets,args.num_beams,
    #                                         all_items=all_items if args.filter_items else None)
    #             all_pred_list.extend(topk_res)
    #             all_gold_list.extend(targets)

    #         # print results
    #         test_results = computeTopNAccuracy(all_gold_list, all_pred_list, topN=[5, 10, 20])
    #         print("=== Warm performance")
    #         print_results(None, None, test_results)
    #         print(f"Warm time costs: {round(time.time()-st_warm, 2)}s")
    
    # st_cold = time.time()
    # # cold performance
    # test_data = load_test_cold_dataset(args)
    # collator = TestCollator(args, tokenizer)
    
    # all_items = test_data.cold_items
    # candidate_trie = Trie([[0] + tokenizer.encode(candidate) for candidate in all_items])
    # prefix_allowed_tokens = prefix_allowed_tokens_fn(candidate_trie)

    # test_loader = DataLoader(test_data, batch_size=args.test_batch_size, collate_fn=collator,
    #                         shuffle=False, num_workers=0, pin_memory=True)
    
    # with torch.no_grad(): # torch.autograd.profiler.profile(use_cuda=True) as prof:
    # # with torch.no_grad(), torch.autograd.profiler.profile(use_cuda=True) as prof:
    #     for prompt_id in prompt_ids:

    #         # test_loader.dataset.set_prompt(prompt_id)
    #         total = 0

    #         all_pred_list = []
    #         all_gold_list = []
    #         st_all = time.time()
    #         for step, batch in enumerate(tqdm(test_loader)):
    #             inputs = batch[0].to(device)
    #             targets = batch[1]
    #             total += len(targets)

    #             output = model.generate(
    #                 input_ids=inputs["input_ids"],
    #                 attention_mask=inputs["attention_mask"],
    #                 max_new_tokens=args.max_new_token, #10
    #                 prefix_allowed_tokens_fn=prefix_allowed_tokens,
    #                 num_beams=args.num_beams,
    #                 num_return_sequences=args.num_beams,
    #                 output_scores=True,
    #                 return_dict_in_generate=True,
    #                 early_stopping=True,
    #             )
                
    #             output_ids = output["sequences"]
    #             scores = output["sequences_scores"]

    #             st = time.time()
    #             output = tokenizer.batch_decode(
    #                 output_ids, skip_special_tokens=True
    #             )

    #             topk_res = get_topk_results(output,scores,targets,args.num_beams,
    #                                         all_items=all_items if args.filter_items else None)
    #             all_pred_list.extend(topk_res)
    #             all_gold_list.extend(targets)

    #         # print results
    #         test_results = computeTopNAccuracy(all_gold_list, all_pred_list, topN=[5, 10, 20])
    #         print("=== Cold performance")
    #         print_results(None, None, test_results)
    #         print(f"Cold time costs: {round(time.time()-st_cold, 2)}s")


if __name__ == "__main__":
    cfg = _load_cfg_from_cli(sys.argv[1:])
    test(cfg)