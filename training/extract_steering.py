"""Representation Control (RepControl / RepEng) Contrastive Activation Steering for Runpod 7B Models.

Based on Bartoszcze et al. (2025 / ACM 2026) — Representation Control for LLMs.
Why: System prompts lose to deeply baked RLHF verbosity/sycophancy priors.
This script takes your exported `data/training/dpo.jsonl` (chosen vs rejected pairs),
extracts contrastive steering vectors `v_l = mean(h_l(chosen) - h_l(rejected))` across
middle Transformer layers on a temporary 24 GB Runpod GPU (~2 minutes, ~$0.02!), and saves
`adapters/steering_vectors.pt` to steer inference activations directly.

Usage on Runpod 24 GB GPU Pod:
    pip install torch transformers accelerate bitsandbytes
    python training/extract_steering.py --model Qwen/Qwen2.5-7B-Instruct --dpo data/training/dpo.jsonl --out adapters/steering_vectors.pt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Extract RepControl contrastive activation steering vectors from DPO pairs")
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    p.add_argument("--dpo", required=True, help="Path to data/training/dpo.jsonl")
    p.add_argument("--out", default="adapters/steering_vectors.pt")
    p.add_argument("--layers", default="12,14,16,18,20", help="Comma-separated Transformer layer indices to steer")
    p.add_argument("--max-pairs", type=int, default=200)
    return p.parse_args()


def apply_steering_hooks(model, vectors: Dict[int, "torch.Tensor"], alpha: float = 1.0) -> list:
    """Attach forward hooks that add `alpha * v_l` to hidden states during generation."""
    handles = []
    layers = model.model.layers

    for layer_idx, vec in vectors.items():
        if layer_idx < 0 or layer_idx >= len(layers):
            continue

        def _make_hook(v):
            def _hook(_module, _inp, out):
                if isinstance(out, tuple):
                    h = out[0] + alpha * v.to(out[0].device, dtype=out[0].dtype)
                    return (h, *out[1:])
                return out + alpha * v.to(out.device, dtype=out.dtype)

            return _hook

        handles.append(layers[layer_idx].register_forward_hook(_make_hook(vec)))
    return handles


def main() -> None:
    args = parse_args()
    dpo_path = Path(args.dpo)
    if not dpo_path.exists():
        raise SystemExit(f"DPO file not found: {dpo_path}")

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = [json.loads(line) for line in dpo_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = rows[: args.max_pairs]
    if not rows:
        raise SystemExit("No DPO pairs found in file.")

    target_layers = [int(x.strip()) for x in args.layers.split(",") if x.strip()]
    print(f"Loading {args.model} to extract RepControl steering vectors on layers {target_layers} from {len(rows)} pairs...")

    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="auto")
    model.eval()

    diffs: Dict[int, List[torch.Tensor]] = {l: [] for l in target_layers}

    with torch.no_grad():
        for row in rows:
            prompt = row["prompt"]
            pos_text = f"{prompt}\nAssistant: {row['chosen']}"
            neg_text = f"{prompt}\nAssistant: {row['rejected']}"

            pos_ids = tokenizer(pos_text, return_tensors="pt", truncation=True, max_length=768).to(model.device)
            neg_ids = tokenizer(neg_text, return_tensors="pt", truncation=True, max_length=768).to(model.device)

            pos_out = model(**pos_ids, output_hidden_states=True)
            neg_out = model(**neg_ids, output_hidden_states=True)

            for l in target_layers:
                # hidden_states[0] is embeddings; layer l output is hidden_states[l + 1]
                if l + 1 < len(pos_out.hidden_states):
                    h_pos = pos_out.hidden_states[l + 1][0, -1, :].float().cpu()
                    h_neg = neg_out.hidden_states[l + 1][0, -1, :].float().cpu()
                    diffs[l].append(h_pos - h_neg)

    vectors: Dict[int, torch.Tensor] = {}
    for l, vecs in diffs.items():
        if vecs:
            mean_diff = torch.stack(vecs, dim=0).mean(dim=0)
            vectors[l] = mean_diff / (mean_diff.norm() + 1e-8)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": args.model, "num_pairs": len(rows), "vectors": vectors}, out_path)
    print(f"Saved {len(vectors)} normalized RepControl steering vectors to {out_path}. Terminate your Runpod Pod now!")


if __name__ == "__main__":
    main()
