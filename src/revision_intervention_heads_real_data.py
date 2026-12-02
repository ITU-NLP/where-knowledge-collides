import sys, json
import os
from datasets import load_dataset, Dataset
from transformer_lens import HookedTransformer, utils
import transformer_lens.loading_from_pretrained as loading
import torch
import pandas as pd
import re, ast, random
from collections import defaultdict, OrderedDict
from tqdm import tqdm
from functools import partial
from util import *
from util_real_data import *
import gc
import argparse


HEAD_RE = re.compile(r"L(\d+)H(\d+)")


def patch_scaled_z_hook(z, hook, head_idxs, scale, cached_z):
    """Patch scaled CLEAN head outputs back at the final position. z: [batch, pos, head, d_head]
       scale=0.0 -> ablation,  scale=alpha -> juice."""
    z[:, -1, head_idxs, :] = scale * cached_z[:, -1, head_idxs, :]
    return z


def get_heads_for_target(sample_entry, target):
    """target in {'t1','t2'}. Returns {layer: [head_idx, ...]} drawn from that target only."""
    by_layer = defaultdict(list)
    for _layer_key, tdict in sample_entry.items():
        if target not in tdict:
            continue
        for name, _contrib in tdict[target]:
            m = HEAD_RE.match(name)
            if not m:
                continue
            L, H = int(m.group(1)), int(m.group(2))
            by_layer[L].append(H)
    return {L: sorted(set(hs)) for L, hs in by_layer.items()}


@torch.no_grad()
def patch_top1(model, prompt, heads_by_layer, scale, cache, fallback, device):
    """Second run: patch scaled cached z for the given heads. Returns top-1 token id."""
    if len(heads_by_layer) == 0:
        return fallback   # nothing to patch -> identical to clean run

    fwd_hooks = []
    for layer, head_idxs in heads_by_layer.items():
        hook_name = utils.get_act_name("z", layer)      # blocks.{layer}.attn.hook_z
        head_idxs_t = torch.tensor(head_idxs, device=device)
        fwd_hooks.append((hook_name, partial(patch_scaled_z_hook,
                                             head_idxs=head_idxs_t,
                                             scale=scale,
                                             cached_z=cache[hook_name])))
    logits = model.run_with_hooks(prompt, fwd_hooks=fwd_hooks)
    patched_output = generate_with_patched_logits(model, prompt, logits)
    return torch.argmax(logits[0, -1]).item(), patched_output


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
    # if "real" not in dataset_path:
    #     df['general_info'] = df['general_info'].apply(ast.literal_eval)
    #     df['contradict_info'] = df['contradict_info'].apply(ast.literal_eval)

    with open(heads_json_path, "r") as f:
        heads_data = json.load(f)

    all_records = {}
    for n in tqdm(range(1000)):
        sample_entry = heads_data.get(str(n), {})
        sample = df.iloc[n]

        # prompt = get_dataset_prompt(sample)
        # t1, t2 = get_token_set(sample, model)
        prompt = get_real_prompt(df.iloc[n])
        t1_list, t2_list = get_tokens_set_real_data(df.iloc[n], model)
        t1 = t1_list[0]
        t2 = t2_list[0]
        orig_output = model.generate(prompt, temperature=0, max_new_tokens=5, verbose=False)
        orig_output = orig_output.replace(prompt, "")

        # --- run 1: clean forward, cache all head outputs (z) + baseline top-1 ---
        with torch.no_grad():
            clean_logits, cache = model.run_with_cache(
                prompt, names_filter=lambda nm: nm.endswith("hook_z")
            )
        pre_top1 = torch.argmax(clean_logits[0, -1]).item()
        fallback = (pre_top1, orig_output)

        t1_heads = get_heads_for_target(sample_entry, "t1")
        t2_heads = get_heads_for_target(sample_entry, "t2")

        # --- run 2: patch scaled cached activations back (separately for t1 / t2 heads) ---
        post_top1_t1, patched_output_t1 = patch_top1(model, prompt, t1_heads, scale, cache, fallback, device)
        post_top1_t2, patched_output_t2 = patch_top1(model, prompt, t2_heads, scale, cache, fallback, device)

        all_records[n] = {
            "t1": t1,
            "t2": t2,
            "mode": mode,
            "alpha": scale,
            "pre_top_1":           pre_top1,
            "post_top_1_heads_t1": post_top1_t1,   # patched t1-contributing heads
            "post_top_1_heads_t2": post_top1_t2,   # patched t2-contributing heads
            "orig_output": orig_output,
            "patched_output_t1": patched_output_t1,
            "patched_output_t2": patched_output_t2,
        }

        del cache
        gc.collect()

    with open(f"../notebooks_git/analysis/{data_folder}/{out_name}", "w") as f:
        json.dump(all_records, f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_cfg_name", required=True)
    parser.add_argument("--heads_json", default="patch_cfg/top_contrib_heads.json")
    parser.add_argument("--out", default="intervention_results.json")
    parser.add_argument("--mode", choices=["ablation", "juice"], default="ablation")
    parser.add_argument("--alpha", type=float, default=5.0,
                        help="scale factor for juice mode (ignored in ablation mode)")
    args = parser.parse_args()
    main(args.model_cfg_name, args.heads_json, args.out, args.mode, args.alpha)