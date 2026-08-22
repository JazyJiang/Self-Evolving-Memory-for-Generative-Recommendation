"""LSAT Task Arithmetic (TA) fusion for dual LoRA adapters."""
import torch
import os
from transformers import T5Config, T5ForConditionalGeneration
from modules.continual_lora import (
    DualContinualLoRALinear, apply_dual_lora, merge_dual_and_unwrap
)


def load_lora_state(path: str, map_location: str = "cpu"):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"LoRA state not found: {path}")
    return torch.load(path, map_location=map_location, weights_only=True)


def fuse_lora_states(long_state: dict, short_state: dict, alpha: float) -> dict:
    """
    Fuse two LoRA state dicts via task arithmetic:
        merged[key] = alpha * long[key] + (1 - alpha) * short[key]
    Skips orig.* weights and historical snapshot matrices.
    """
    merged = {}
    for key in long_state:
        if key.endswith(".orig.weight") or key.endswith(".orig.bias"):
            merged[key] = long_state[key]
            continue
        if ".long_matrices." in key or ".short_matrices." in key:
            continue
        short_val = short_state.get(key)
        long_val = long_state[key]
        if short_val is not None:
            merged[key] = alpha * long_val + (1.0 - alpha) * short_val
        else:
            merged[key] = long_val
    return merged


def build_fused_model(long_lora_path: str, short_lora_path: str,
                      alpha: float, base_model: str = "google-t5/t5-small",
                      num_blocks: int = 5, option: str = "kldiv",
                      lora_r: int = 8, lora_alpha: float = 16, lora_dropout: float = 0.05,
                      config_dir: str = ""):
    """
    Build a fused model for LSAT-TA inference.

    If config_dir is provided, use config.json from that directory (which has
    the correct vocab_size from training with added tokens).  Otherwise fall
    back to the pretrained base_model config.
    """
    long_state = load_lora_state(long_lora_path)
    short_state = load_lora_state(short_lora_path)
    fused_state = fuse_lora_states(long_state, short_state, alpha)

    if config_dir and os.path.isdir(config_dir):
        config = T5Config.from_pretrained(config_dir)
    else:
        config = T5Config.from_pretrained(base_model)
    model = T5ForConditionalGeneration.from_pretrained(
        base_model, config=config, ignore_mismatched_sizes=True)

    apply_dual_lora(model, r=lora_r, alpha=lora_alpha, dropout=lora_dropout,
                    num_blocks=num_blocks, option=option)

    missing, unexpected = model.load_state_dict(fused_state, strict=False)
    if missing:
        print(f"[TA fuse] Missing keys: {len(missing)}")
    if unexpected:
        print(f"[TA fuse] Unexpected keys: {len(unexpected)}")

    model = merge_dual_and_unwrap(model, branch="short")
    return model


def search_best_alpha(long_lora_path: str, short_lora_path: str,
                       alpha_grid, ckpt_output_dir: str,
                       base_model: str = "google-t5/t5-small",
                       num_blocks: int = 5, option: str = "kldiv",
                       lora_r: int = 8, lora_alpha: float = 16, lora_dropout: float = 0.05,
                       config_dir: str = ""):
    """Grid search over alpha, save all fused models."""
    for alpha in alpha_grid:
        out_dir = os.path.join(ckpt_output_dir, f"ta_alpha_{alpha:.2f}")
        os.makedirs(out_dir, exist_ok=True)
        model = build_fused_model(
            long_lora_path, short_lora_path, alpha,
            base_model=base_model, num_blocks=num_blocks,
            option=option, lora_r=lora_r, lora_alpha=lora_alpha,
            lora_dropout=lora_dropout, config_dir=config_dir)
        model.save_pretrained(out_dir)
        print(f"[TA] alpha={alpha:.2f} saved to {out_dir}")
    print(f"[TA] Built {len(alpha_grid)} fused models; alpha search done")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--long_lora", required=True)
    ap.add_argument("--short_lora", required=True)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--base_model", default="google-t5/t5-small")
    ap.add_argument("--num_blocks", type=int, default=5)
    ap.add_argument("--option", default="kldiv")
    ap.add_argument("--lora_r", type=int, default=8)
    ap.add_argument("--lora_alpha", type=float, default=16)
    ap.add_argument("--lora_dropout", type=float, default=0.05)
    ap.add_argument("--output_dir", required=True)
    a = ap.parse_args()
    config_dir = os.path.dirname(a.short_lora) if os.path.isdir(os.path.dirname(a.short_lora)) else ""
    model = build_fused_model(
        a.long_lora, a.short_lora, a.alpha,
        base_model=a.base_model, num_blocks=a.num_blocks,
        option=a.option, lora_r=a.lora_r, lora_alpha=a.lora_alpha,
        lora_dropout=a.lora_dropout, config_dir=config_dir)
    model.save_pretrained(a.output_dir)
    print(f"[TA fuse] alpha={a.alpha:.2f} saved to {a.output_dir}")
