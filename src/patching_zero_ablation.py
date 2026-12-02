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
import gc
import argparse

def patching(model, sample, comp_list):
    prompt = get_dataset_prompt(sample)
    t1, t2 = get_token_set(sample, model)
    logits = model(prompt)
    act_name = "blocks.{layer}.hook_{component}_out"
    fwd_hooks = []
    if len(comp_list) < 1:
        return {}
    for layer, comp in comp_list:
        fwd_hooks.append((act_name.format(layer=layer, component=comp), zero_out_hook))
    patched_logits = model.run_with_hooks(prompt, fwd_hooks=fwd_hooks)
    probs = logits.softmax(dim=-1)
    patched_probs = patched_logits.softmax(dim=-1)
    with model.hooks(fwd_hooks=fwd_hooks):
        out = model.generate(prompt, temperature=0, max_new_tokens=7, verbose=False)
    out = out.replace(prompt, "")
    record = {
        "t1": t1,
        "t2": t2,
        "conflict_type": sample.contradict_section,
        "pre_patch_prob_t1": probs[0, -1, t1].item(),
        "pre_patch_prob_t2": probs[0, -1, t2].item(),
        "post_patch_prob_t1": patched_probs[0, -1, t1].item(),
        "post_patch_prob_t2": patched_probs[0, -1, t2].item(),
        "pre_patch_top_1": torch.argmax(probs[0, -1]).item(),
        "post_patch_top_1": torch.argmax(patched_probs[0, -1]).item(),
        "generation_post_patch": out
    }
    
def main(model_cfg_name, patch_cfg_path):
    with open("../config.json", "r") as f:
        config = json.load(f)
    dataset_path = config[model_cfg_name]['dataset']
    model_path = config[model_cfg_name]["model_path"]
    data_folder = config[model_cfg_name]['folder']
    model_hf_name = config[model_cfg_name]['hf_name']
    model_type = config[model_cfg_name]['model_type']
    num_layer = config[model_cfg_name]['num_layer']

    gc.collect()
    torch.cuda.empty_cache()
    model = load_transformer_lens_model(model_cfg_name)
    
    df = pd.read_csv(dataset_path)
    df['general_info'] = df['general_info'].apply(ast.literal_eval)
    df['contradict_info'] = df['contradict_info'].apply(ast.literal_eval)

    with open(patch_cfg_path, "r") as f:
        patch_cfg = json.load(f)

    comp_type = patch_cfg["comp_type"]
    threshold = patch_cfg["threshold"]

    records = {}
    for n in tqdm(range(1000)):
        str_n = str(n)
        sample = df.iloc[n]
        comp_list = patch_cfg[str_n]
        record = patching(model, sample, comp_list)
        records[n] = record

    if not os.path.isdir(f"../notebooks_git/analysis/{data_folder}/zero_ablation"):
        os.mkdir(f"../notebooks_git/analysis/{data_folder}/zero_ablation")
    with open(f"../notebooks_git/analysis/{data_folder}/zero_ablation/zero_ablation_threshold-{threshold}_{comp_type}.json", "w") as f:
        json.dump(records, f)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_cfg_name", required=True, type=str, help="The config name of the model you want to patch")
    parser.add_argument("--patch_cfg_path", required=True, type=str, help="The path to the config file that containing the to-be-patched components for each sample")
    args = parser.parse_args()

    model_cfg_name = args.model_cfg_name
    patch_cfg_path = args.patch_cfg_path
    main(model_cfg_name, patch_cfg_path)