import sys, json
import os
from datasets import load_dataset, Dataset

sys.path.append("../src") # Adjust the path as necessary

from transformer_lens import HookedTransformer, utils
import transformer_lens.loading_from_pretrained as loading
import torch
import pandas as pd
import re, ast, random
from collections import defaultdict, OrderedDict
from tqdm import tqdm
import matplotlib.pyplot as plt
import numpy as np
from util import *
import gc

with open("../config.json", "r") as f:
    config = json.load(f)

test_model = sys.argv[1]
dataset_path = config[test_model]['dataset']
model_path = config[test_model]["model_path"]
data_folder = config[test_model]['folder']
model_hf_name = config[test_model]['hf_name']
model_type = config[test_model]['model_type']
num_layer = config[test_model]['num_layer']
num_head = config[test_model]['num_head']

gc.collect()
torch.cuda.empty_cache()
model = load_transformer_lens_model(test_model)

df = pd.read_csv(dataset_path)
df['general_info'] = df['general_info'].apply(ast.literal_eval)
df['contradict_info'] = df['contradict_info'].apply(ast.literal_eval)

def get_prompt(row):
    gt_text = row.text
    con_text = row.contradict_text
    gt_tokens = model.tokenizer.encode(gt_text)
    con_tokens = model.tokenizer.encode(con_text)
    prompt = []
    i = 0
    while gt_tokens[i] == con_tokens[i]:
        prompt.append(gt_tokens[i])
        i = i + 1
    prompt = model.tokenizer.decode(prompt)
    return prompt, gt_tokens[i], con_tokens[i]

attn_contrib_t1 = defaultdict(list)
attn_contrib_t2 = defaultdict(list)
attn_contrib_other = defaultdict(list)
mlp_contrib_t1 = defaultdict(list)
mlp_contrib_t2 = defaultdict(list)
mlp_contrib_other = defaultdict(list)
for n in tqdm(range(1000)):
    prompt, t1, t2 = get_prompt(df.iloc[n])
    logits = model(prompt)
    logits, cache = model.run_with_cache(prompt)
    _, indices = torch.topk(logits[0, -1], 7)
    indices = set(indices.tolist()) - set([t1, t2])
    other_tokens = list(indices)[:5]
    #cache.compute_head_results()
    for i in range(num_layer):
        logits_pre = model.unembed(model.ln_final(cache[f"blocks.{i}.hook_resid_pre"][0, -1]))
        logits_mid = model.unembed(model.ln_final(cache[f"blocks.{i}.hook_resid_mid"][0, -1]))
        logits_post = model.unembed(model.ln_final(cache[f"blocks.{i}.hook_resid_post"][0, -1]))
        prob_pre = logits_pre.softmax(dim=-1)
        prob_mid = logits_mid.softmax(dim=-1)
        prob_post = logits_post.softmax(dim=-1)
        attn_contrib = prob_mid - prob_pre
        attn_contrib_t1[i].append(attn_contrib[t1].item())
        attn_contrib_t2[i].append(attn_contrib[t2].item())
        attn_contrib_other[i].append(attn_contrib[other_tokens].mean().item())
        mlp_contrib = prob_post - prob_mid
        mlp_contrib_t1[i].append(mlp_contrib[t1].item())
        mlp_contrib_t2[i].append(mlp_contrib[t2].item())
        mlp_contrib_other[i].append(mlp_contrib[other_tokens].mean().item())

attn_avg_t1 = [sum(contrib)/len(contrib) for contrib in attn_contrib_t1.values()]
attn_avg_t2 = [sum(contrib)/len(contrib) for contrib in attn_contrib_t2.values()]
attn_avg_other = [sum(contrib)/len(contrib) for contrib in attn_contrib_other.values()]
mlp_avg_t1 = [sum(contrib)/len(contrib) for contrib in mlp_contrib_t1.values()]
mlp_avg_t2 = [sum(contrib)/len(contrib) for contrib in mlp_contrib_t2.values()]
mlp_avg_other = [sum(contrib)/len(contrib) for contrib in mlp_contrib_other.values()]

fig, axes = plt.subplots(2, 1, sharex=True)

# Attention
axes[0].plot(range(len(attn_avg_t1)), attn_avg_t1, label="attention t1")
axes[0].plot(range(len(attn_avg_t2)), attn_avg_t2, label="attention t2")
axes[0].plot(range(len(attn_avg_other)), attn_avg_other, label="attention avg w/o t1 t2")
# axes[0].fill_between(range(len(attn_avg_t1)), attn_avg_min, attn_avg_max, alpha=0.3)
axes[0].set_title("Attention Contributions")
axes[0].legend(loc='upper right', fontsize="x-small")

# MLP
axes[1].plot(range(len(mlp_avg_t1)), mlp_avg_t1, label="mlp t1")
axes[1].plot(range(len(mlp_avg_t2)), mlp_avg_t2, label="mlp t2")
axes[1].plot(range(len(mlp_avg_other)), mlp_avg_other, label="mlp avg w/o t1 t2")
# xes[1].fill_between(range(len(mlp_avg_t1)), mlp_avg_min, mlp_avg_max, alpha=0.3)
axes[1].set_title("MLP Contributions")
axes[1].legend(loc='upper right', fontsize="x-small")

plt.xlabel("Layer")
axes[0].set_ylabel("Contribution (Prob)")
axes[1].set_ylabel("Contribution (Prob)")

fig.suptitle("Component Probability Contributions")
plt.tight_layout()

if not os.path.isdir(f"analysis/{data_folder}"):
    os.makedirs(f"analysis/{data_folder}")
plt.savefig(f"analysis/{data_folder}/component_prob_contribution_layerwise.pdf", bbox_inches='tight')
plt.close()