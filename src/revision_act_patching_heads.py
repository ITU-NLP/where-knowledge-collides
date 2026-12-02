import json
import re
import random
import gc
import argparse
from collections import defaultdict
from functools import partial

import torch
import pandas as pd
from transformer_lens import utils
from tqdm import tqdm

from util import *


HEAD_RE = re.compile(r"L(\d+)H(\d+)")


def get_source_prompt_idx(token, template_name, df_out):
    """Pick a source prompt (idx >= 1000) whose model output for this template == token.
       Returns None if none exists."""
    cands = df_out[1000:].loc[df_out[template_name] == token].index
    if len(cands) == 0:
        return None
    return random.choice(list(cands))


def patch_z_hook(z, hook, head_idxs, source_z):
    """Replace target heads' last-position output with the source run's. z: [batch, pos, head, d_head]"""
    z[:, -1, head_idxs, :] = source_z[:, -1, head_idxs, :].to(z.dtype).to(z.device)
    return z


def get_heads_for_target(sample_entry, target):
    """target in {'t1','t2'}. Returns {layer: [head_idx, ...]} from that target only."""
    by_layer = defaultdict(list)
    for _layer_key, tdict in sample_entry.items():
        if target not in tdict:
            continue
        for name, _contrib in tdict[target]:
            m = HEAD_RE.match(name)
            if not m:
                continue
            by_layer[int(m.group(1))].append(int(m.group(2)))
    return {L: sorted(set(hs)) for L, hs in by_layer.items()}


@torch.no_grad()
def cache_z(model, prompt, layers):
    """Clean run on `prompt`, caching hook_z only for the given layers. Returns cache or None."""
    if not layers:
        return None
    names = {utils.get_act_name("z", L) for L in layers}
    _, cache = model.run_with_cache(prompt, names_filter=lambda nm: nm in names)
    return cache


@torch.no_grad()
def patch_top1(model, prompt, heads_by_layer, source_cache, fallback, device):
    """Patch source z into target run for the given heads.

    Returns (logits, generated_text). If there are no heads to patch or no
    source cache available, returns `fallback` unchanged (expected to already
    be a (logits, generated_text) tuple, e.g. the clean/original run's output)
    so downstream code can treat both branches identically.
    """
    if len(heads_by_layer) == 0 or source_cache is None:
        return fallback

    fwd_hooks = []
    for layer, head_idxs in heads_by_layer.items():
        hook_name = utils.get_act_name("z", layer)
        head_idxs_t = torch.tensor(head_idxs, device=device)
        fwd_hooks.append((hook_name, partial(patch_z_hook,
                                             head_idxs=head_idxs_t,
                                             source_z=source_cache[hook_name])))
    patched_logits = model.run_with_hooks(prompt, fwd_hooks=fwd_hooks)
    patched_out = generate_with_patched_logits(model, prompt, patched_logits)
    return patched_logits, patched_out


def main(model_cfg_name, heads_json_path, out_name, mode, source_model_cfg_name, seed):
    random.seed(seed)
    with open("../config.json", "r") as f:
        config = json.load(f)
    dataset_path = config[model_cfg_name]['dataset']
    data_folder  = config[model_cfg_name]['folder']

    gc.collect(); torch.cuda.empty_cache()
    model = load_transformer_lens_model(model_cfg_name)
    device = next(model.parameters()).device

    # source model only needed for cross_model
    source_model = None
    if mode == "cross_model":
        assert source_model_cfg_name is not None, "cross_model requires --source_model_cfg_name"
        source_model = load_transformer_lens_model(source_model_cfg_name)
        assert source_model.cfg.d_head == model.cfg.d_head and \
               source_model.cfg.n_heads == model.cfg.n_heads, \
               "cross_model patching needs matching (n_heads, d_head) at hook_z"

    # df_out (model's own outputs) only needed for cross_run source selection
    df_out = None
    if mode == "cross_run":
        df_out = pd.read_csv(f"../notebooks_git/analysis/{data_folder}/model_outputs.csv")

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
        template_name = sample.template_name

        # baseline (target model, clean)
        with torch.no_grad():
            orig_logits = model(prompt)

        if torch.argmax(orig_logits[0, -1]).item() == t1:
            continue
        t1_heads = get_heads_for_target(sample_entry, "t1")
        t2_heads = get_heads_for_target(sample_entry, "t2")
        
        original_prob = orig_logits.softmax(dim=-1) 
        orig_out = model.generate(prompt, temperature=0, max_new_tokens=5, verbose=False)
        orig_out = orig_out.replace(prompt, "")

        rec = {
            "t1": t1,
            "t2": t2,
            "mode": mode,
            "original_prob_t1": original_prob[0, -1, t1].item(),
            "original_prob_t2": original_prob[0, -1, t2].item(),
            "original_generated_5_tokens": orig_out,
            "n_heads_t1": sum(len(v) for v in t1_heads.values()),
            "n_heads_t2": sum(len(v) for v in t2_heads.values()),
        }

        fallback = (orig_logits, orig_out)

        if mode == "cross_model":
            # same prompt, source = other model. Cache union of needed layers once.
            src_cache = cache_z(source_model, prompt, set(t1_heads) | set(t2_heads))
            # NOTE: we only patch t2's heads here (not t1's). "patched_prob_t1"
            # below is therefore "P(t1) after patching t2's heads", not the
            # result of a separate t1-head patch run.
            # rec["patched_logits_heads_t1"] = patch_top1(model, prompt, t1_heads, src_cache, fallback, device)
            patched_logits, patched_out = patch_top1(model, prompt, t2_heads, src_cache, fallback, device)

        else:  # cross_run: each target's heads patched from a prompt that outputs that token
            # --- t1 heads <- source prompt whose output == t1 ---
            # src_idx_t1 = get_source_prompt_idx(t1, template_name, df_out) if t1_heads else None
            # cache_t1 = None
            # if src_idx_t1 is not None:
            #     src_prompt = get_dataset_prompt(df.iloc[src_idx_t1], template_name=template_name)
            #     cache_t1 = cache_z(model, src_prompt, set(t1_heads))
            # rec["src_idx_t1"] = src_idx_t1
            # rec["patched_logits_heads_t1"] = patch_top1(model, prompt, t1_heads, cache_t1, fallback, device)

            # --- t2 heads <- source prompt whose output == t1 ---
            src_idx_t2 = get_source_prompt_idx(t1, template_name, df_out) if t2_heads else None
            cache_t2 = None
            if src_idx_t2 is not None:
                src_prompt = get_dataset_prompt(df.iloc[src_idx_t2], template_name=template_name)
                cache_t2 = cache_z(model, src_prompt, set(t2_heads))
            rec["src_idx_t2"] = src_idx_t2
            patched_logits, patched_out = patch_top1(model, prompt, t2_heads, cache_t2, fallback, device)

        patched_prob = patched_logits.softmax(dim=-1)
        rec["patched_prob_t1"] = patched_prob[0, -1, t1].item()
        rec["patched_prob_t2"] = patched_prob[0, -1, t2].item()
        rec["patch_generated_5_tokens"] = patched_out

        all_records[n] = rec
        gc.collect()

    with open(f"../notebooks_git/analysis/{data_folder}/{out_name}", "w") as f:
        json.dump(all_records, f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_cfg_name", required=True)
    parser.add_argument("--heads_json", default="patch_cfg/top_contrib_heads.json")
    parser.add_argument("--out", default="patch_results.json")
    parser.add_argument("--mode", choices=["cross_run", "cross_model"], default="cross_run")
    parser.add_argument("--source_model_cfg_name", default=None,
                        help="required for --mode cross_model")
    parser.add_argument("--seed", type=int, default=0,
                        help="seed for random source-prompt choice (cross_run)")
    args = parser.parse_args()
    main(args.model_cfg_name, args.heads_json, args.out,
         args.mode, args.source_model_cfg_name, args.seed)