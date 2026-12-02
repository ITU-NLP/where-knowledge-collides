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

with open("../config.json", "r") as f:
    config = json.load(f)

# def get_prompt(row, model):
#     gt_text = row.text
#     cf_text = row.contradict_text
#     gt_tokens = model.tokenizer.encode(gt_text)
#     cf_tokens = model.tokenizer.encode(cf_text)
#     prompt = []
#     i = 0
#     while gt_tokens[i] == cf_tokens[i]:
#         prompt.append(gt_tokens[i])
#         i = i + 1
#     prompt = model.tokenizer.decode(prompt)
#     return prompt, gt_tokens[i], cf_tokens[i]

def main(target_model_cfg, source_model_cfg, start_layer, end_layer, start_sample, end_sample, component="attn"):
    target_dataset_path = config[target_model_cfg]['dataset']
    target_model_path = config[target_model_cfg]["model_path"]
    target_data_folder = config[target_model_cfg]['folder']
    target_model_hf_name = config[target_model_cfg]['hf_name']
    target_model_type = config[target_model_cfg]['model_type']
    
    source_dataset_path = config[source_model_cfg]['dataset']
    source_model_path = config[source_model_cfg]["model_path"]
    source_data_folder = config[source_model_cfg]['folder']
    source_model_hf_name = config[source_model_cfg]['hf_name']
    source_model_type = config[source_model_cfg]['model_type']

    gc.collect()
    torch.cuda.empty_cache()
    
    target_model = HookedTransformer.from_pretrained(target_model_hf_name)
    target_model_cfg = loading.get_pretrained_model_config(
        target_model_path,
        hf_cfg={},
        fold_ln=True,
    )
    
    target_state_dict = loading.get_pretrained_state_dict(
        target_model_path, target_model_cfg
    )
    
    target_state_dict = {k: v.to(device='cuda', non_blocking=True) for k, v in target_state_dict.items()}
    target_model.load_and_process_state_dict(target_state_dict)

    source_model = HookedTransformer.from_pretrained(source_model_hf_name)
    source_model_cfg = loading.get_pretrained_model_config(
        source_model_path,
        hf_cfg={},
        fold_ln=True,
    )
    
    source_state_dict = loading.get_pretrained_state_dict(
        source_model_path, source_model_cfg
    )
    
    source_state_dict = {k: v.to(device='cuda', non_blocking=True) for k, v in source_state_dict.items()}
    source_model.load_and_process_state_dict(source_state_dict)

    df = pd.read_csv(target_dataset_path)
    df['general_info'] = df['general_info'].apply(ast.literal_eval)
    df['contradict_info'] = df['contradict_info'].apply(ast.literal_eval)

    def attn_out_patching_hook(original_act, hook, patch_act):
        original_act[:, -1, ...] = patch_act[:, -1, ...]
        return original_act

    def generate_with_patched_logits(prompt, patched_logits):
        next_token = model.tokenizer.decode(torch.argmax(patched_logits[0, -1], dim=-1))
        new_prompt = prompt + next_token
        out = model.generate(new_prompt, temperature=0, max_new_tokens=5, verbose=False)
        return out.replace(prompt, "")
    
    def cross_activation_patching(
        activation_name,
        source_act,
        prompt_set
    ):
        prompt, t1, t2 = prompt_set
        
        current_hook = partial(
            attn_out_patching_hook,
            patch_act = source_act
        )
        patched_logits = target_model.run_with_hooks(
            prompt,
            fwd_hooks=[(activation_name, current_hook)]
        )
        original_logits = target_model(prompt)
    
        patched_prob = patched_logits.softmax(dim=-1)
        original_prob = original_logits.softmax(dim=-1)
    
        patched_top_5_values, patched_top_5_indices = torch.topk(patched_logits[0, -1], k=5)
        original_top_5_values, original_top_5_indices = torch.topk(original_logits[0, -1], k=5)
        patched_top_5_prob = patched_prob[0, -1, patched_top_5_indices]
        original_top_5_prob = original_prob[0, -1, original_top_5_indices]
    
        patched_top_5_values = [value.item() for value in patched_top_5_values]
        original_top_5_values = [value.item() for value in original_top_5_values]
        patched_top_5_indices = [idx.item() for idx in patched_top_5_indices]
        original_top_5_indices = [idx.item() for idx in original_top_5_indices]
        patched_top_5_prob = [prob.item() for prob in patched_top_5_prob]
        original_top_5_prob = [prob.item() for prob in original_top_5_prob]
        
        return {
            "original_prob_t1": original_prob[0, -1, t1].item(),
            "original_prob_t2": original_prob[0, -1, t2].item(),
            "patched_prob_t1": patched_prob[0, -1, t1].item(),
            "patched_prob_t2": patched_prob[0, -1, t2].item(),
            "original_top_5": original_top_5_indices,
            "original_prob_top_5": original_top_5_prob,
            "patched_top_5": patched_top_5_indices,
            "patched_prob_top_5": patched_top_5_prob,
        }

    records = defaultdict(dict)
    for n in tqdm(range(start_sample, end_sample+1)):
        # prompt, t1, t2 = get_prompt(df.iloc[n], source_model)
        prompt = get_dataset_prompt(df.iloc[n])
        t1, t2 = get_token_set(df.iloc[n], target_model)
        _, source_cache = source_model.run_with_cache(prompt) 
        for layer in range(start_layer, end_layer+1):
            activation_name = f'blocks.{layer}.hook_{component}_out'
            source_act = source_cache[activation_name]
            records[n][layer] = cross_activation_patching(
                activation_name, source_act, (prompt, t1, t2)
            )
    # if not os.path.isdir(f"../notebooks_git/analysis/{target_data_folder}"):
    os.makedirs(f"../notebooks_git/analysis/{target_data_folder}/cmap", exist_ok=True)
    with open(f"../notebooks_git/analysis/{target_data_folder}/cmap/cross_model_patching_{source_model_type}_to_{target_model_type}_{component}_L{start_layer}_{end_layer}.json", "w") as f:
        json.dump(records, f)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--target_model_cfg", required=True, type=str, help="The config name of the model you want to patch")
    parser.add_argument("--source_model_cfg", required=True, type=str, help="The config name of the model you want to get cached activation for patching")
    parser.add_argument("--start_layer", required=True, type=int, help="The first layer to patch")
    parser.add_argument("--end_layer", required=True, type=int, help="The final layer to patch")
    parser.add_argument("--start_sample", required=True, type=int, help="The first sample to patch")
    parser.add_argument("--end_sample", required=True, type=int, help="The final sample to patch")
    parser.add_argument("--component", type=str, default="attn", help="The component you want to patch, options are [\"attn\", \"mlp\"], default \"attn\"")
    args = parser.parse_args()

    target_model_cfg = args.target_model_cfg
    source_model_cfg = args.source_model_cfg
    start_layer = args.start_layer
    end_layer = args.end_layer
    start_sample = args.start_sample
    end_sample = args.end_sample
    component = args.component
    main(target_model_cfg, source_model_cfg, start_layer, end_layer, start_sample, end_sample, component)