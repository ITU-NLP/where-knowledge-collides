import sys, json
import os
from datasets import load_dataset, Dataset
from transformer_lens import HookedTransformer, utils
import transformer_lens.loading_from_pretrained as loading
import torch
import pandas as pd
import re, ast, random
from collections import OrderedDict
from tqdm import tqdm
from functools import partial
from util import *
import gc
import argparse


HEAD_RE = re.compile(r"L(\d+)H(\d+)")



def patch_scaled_z_hook(z, hook, head_idxs, scale, cached_z):
    """Patch scaled CLEAN head outputs back at the final position. z: [batch, pos, head, d_head]
       scale=0.0 -> ablation,  scale=alpha -> juice."""
    z[:, -1, head_idxs, :] = scale * cached_z[:, -1, head_idxs, :]
    return z


def get_layer_heads_top5(sample_entry, min_count=5):
    """sample_entry: {layer_str: {"L{layer}H{head}": count, ...}, ...} as found in
    top_heads_per_layer/*_top_heads_t2_per_layer_top5.json.

    Keeps only heads whose count == min_count (i.e. heads that showed up as a
    top head in every one of the 5 counted runs). Returns {layer: [head_idx, ...]}.
    """
    by_layer = {}
    for layer_key, head_counts in sample_entry.items():
        heads = []
        for name, count in head_counts.items():
            if count != min_count:
                continue
            m = HEAD_RE.match(name)
            if not m:
                continue
            heads.append(int(m.group(2)))
        if heads:
            by_layer[int(layer_key)] = sorted(set(heads))
    return by_layer


@torch.no_grad()
def patch_top1(model, prompt, heads_by_layer, scale, cache, fallback_top1, device):
    """Second run: patch scaled cached z for the given heads. Returns top-1 token id."""
    if len(heads_by_layer) == 0:
        return fallback_top1   # nothing to patch -> identical to clean run

    fwd_hooks = []
    for layer, head_idxs in heads_by_layer.items():
        hook_name = utils.get_act_name("z", layer)      # blocks.{layer}.attn.hook_z
        head_idxs_t = torch.tensor(head_idxs, device=device)
        fwd_hooks.append((hook_name, partial(patch_scaled_z_hook,
                                             head_idxs=head_idxs_t,
                                             scale=scale,
                                             cached_z=cache[hook_name])))
    logits = model.run_with_hooks(prompt, fwd_hooks=fwd_hooks)
    return torch.argmax(logits[0, -1]).item()


def main(model_cfg_name, heads_json_path, out_name, mode, alpha):
    # ablation patches zeros; juice patches alpha * clean activation
    scale = 0.0 if mode == "ablation" else alpha

    with open("../config.json", "r") as f:
        config = json.load(f)
    dataset_path = config[model_cfg_name]['dataset']
    data_folder = config[model_cfg_name]['folder']

    gc.collect()
    torch.cuda.empty_cache()
    model = load_transformer_lens_model(model_cfg_name)
    device = next(model.parameters()).device

    df = pd.read_csv(dataset_path)
    df['general_info'] = df['general_info'].apply(ast.literal_eval)
    df['contradict_info'] = df['contradict_info'].apply(ast.literal_eval)

    with open(heads_json_path, "r") as f:
        heads_data = json.load(f)

    all_records = {}
    for n in tqdm(range(1000)):
        sample_entry = heads_data.get(str(n), {})
        sample = df.iloc[n]

        prompt = get_dataset_prompt(sample)
        t1, t2 = get_token_set(sample, model)

        # --- run 1: clean forward, cache all head outputs (z) + baseline top-1 ---
        with torch.no_grad():
            clean_logits, cache = model.run_with_cache(
                prompt, names_filter=lambda nm: nm.endswith("hook_z")
            )
        pre_top1 = torch.argmax(clean_logits[0, -1]).item()
        if pre_top1 == t1:
            continue

        layer_heads = get_layer_heads_top5(sample_entry, min_count=5)

        # --- run 2: patch each layer's (count==5) heads separately, one run per layer ---
        layers_rec = {}
        for layer, head_idxs in layer_heads.items():
            post_top1 = patch_top1(model, prompt, {layer: head_idxs}, scale, cache, pre_top1, device)
            layers_rec[str(layer)] = {
                "heads_used": [f"L{layer}H{h}" for h in head_idxs],
                "post_top_1": post_top1,
            }

        all_records[n] = {
            "t1": t1,
            "t2": t2,
            "conflict_type": sample.contradict_section,
            "mode": mode,
            "alpha": scale,
            "pre_top_1": pre_top1,
            "layers": layers_rec,
        }

        del cache
        gc.collect()

    with open(f"../notebooks_git/analysis/{data_folder}/{out_name}", "w") as f:
        json.dump(all_records, f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_cfg_name", required=True)
    parser.add_argument("--heads_json", default=None, help="head cfg file for intervention")
    parser.add_argument("--out", default="intervention_results.json")
    parser.add_argument("--mode", choices=["ablation", "juice"], default="ablation")
    parser.add_argument("--alpha", type=float, default=5.0,
                        help="scale factor for juice mode (ignored in ablation mode)")
    args = parser.parse_args()

    main(args.model_cfg_name, args.heads_json, args.out, args.mode, args.alpha)
