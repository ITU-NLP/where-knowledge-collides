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

def attn_out_patching_hook(original_act, hook, patch_act):
    original_act[:, -1, ...] = patch_act[:, -1, ...]
    return original_act

def get_source_prompt_idx(token, template_name, df_out):
    if len(df_out[1000:].loc[df_out[template_name] == token]) < 1:
        return -1
    else:
        return random.choice(df_out[1000:].loc[df_out[template_name] == token].index)

def patching(model, sample, comp_list, cache):
    prompt = get_dataset_prompt(sample)
    t1, t2 = get_token_set(sample, model)
    logits = model(prompt)
    act_name = "blocks.{}.hook_{}_out"
    fwd_hooks = []
    if len(comp_list) < 1:
        return {}
    for layer, comp in comp_list.items():
        comp_act_name = act_name.format(layer, comp)
        patch_hook = partial(attn_out_patching_hook, patch_act=cache[comp_act_name])
        fwd_hooks.append((comp_act_name, patch_hook))
    patched_logits = model.run_with_hooks(prompt, fwd_hooks=fwd_hooks)
    probs = logits.softmax(dim=-1)
    patched_probs = patched_logits.softmax(dim=-1)
    # with model.hooks(fwd_hooks=fwd_hooks):
    #     out = model.generate(prompt, temperature=0, max_new_tokens=7, verbose=False)
    # out = out.replace(prompt, "")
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
        # "generation_post_patch": out
    }
    return record
    
def main(model_cfg_name, start_layer, end_layer):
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

    df_out = pd.read_csv(f"../notebooks_git/analysis/{data_folder}/model_outputs.csv")

    all_records = {}
    for n in tqdm(range(1000)):
        sample = df.iloc[n]
        t1, t2 = get_token_set(sample, model)
        template_name = sample.template_name
        patch_token = t1 if df_out.iloc[n][template_name] != t1 else t2
        patch_idx = get_source_prompt_idx(patch_token, template_name, df_out)
        if patch_idx == -1:
            all_records[n] = {}
            continue
        source_prompt = get_dataset_prompt(df.iloc[patch_idx], template_name=template_name)
        _, cache = model.run_with_cache(source_prompt)
        records = []
        for layer in range(start_layer, end_layer+1):
            comp_list = {layer:"attn"}
            record = patching(model, sample, comp_list, cache)
            records.append(record)
        all_records[n] = records

    # if not os.path.isdir(f"../notebooks_git/analysis/{data_folder}/act_patching"):
    os.makedirs(f"../notebooks_git/analysis/{data_folder}/act_patching", exist_ok=True)
    with open(f"../notebooks_git/analysis/{data_folder}/act_patching/activation_patching.json", "w") as f:
        json.dump(all_records, f)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_cfg_name", required=True, type=str, help="The config name of the model you want to patch")
    parser.add_argument("--start_layer", required=True, type=int, help="first patching layer")
    parser.add_argument("--end_layer", required=True, type=int, help="last patching layer")
    args = parser.parse_args()

    model_cfg_name = args.model_cfg_name
    start_layer = args.start_layer
    end_layer = args.end_layer
    main(model_cfg_name, start_layer, end_layer)