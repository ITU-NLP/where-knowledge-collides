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
import matplotlib.pyplot as plt
from util import *
import numpy as np
import matplotlib.colors as mcolors
from scipy import stats
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, accuracy_score, f1_score

with open("../config.json", "r") as f:
    config = json.load(f)

test_model = sys.argv[1]
rand = bool(int(sys.argv[2]))

dataset_path = config[test_model]['dataset']
model_path = config[test_model]["model_path"]
data_folder = config[test_model]['folder']
model_hf_name = config[test_model]['hf_name']
model_type = config[test_model]['model_type']
num_layer = config[test_model]['num_layer']
num_head = config[test_model]['num_head']

import gc
gc.collect()
torch.cuda.empty_cache()

model = load_transformer_lens_model(test_model)

df = pd.read_csv(dataset_path)
if "real" not in dataset_path:
    df['general_info'] = df['general_info'].apply(ast.literal_eval)
    df['contradict_info'] = df['contradict_info'].apply(ast.literal_eval)

def get_contributions(cache):
    cache.compute_head_results()
    stack, labels = cache.get_full_resid_decomposition(expand_neurons=False, return_labels=True)
    scaled = cache.apply_ln_to_stack(stack, layer=-1, pos_slice=-1) 
    contributions = scaled[:, 0, -1, :] @ model.W_U
    return contributions, labels

# Only for real data
def get_tokens_set_real_data(row, model):
    t1_list = model.tokenizer.encode(row.obj, add_special_tokens=False)
    t2_list = model.tokenizer.encode(row.replace_name, add_special_tokens=False)
    return t1_list, t2_list
    
def get_real_prompt(row):
    return row.prompt.strip()

head_dict = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
# k_list = [5, 10, 15, 20, 25, 30]
p_list = [n/100 for n in range(1, 16)]
lim = num_layer * num_head
k_list = [int(lim*p) for p in p_list]

if not rand:
    with torch.no_grad():
        for n in tqdm(range(1000)):
            sample = df.iloc[n]
            if "real" not in dataset_path:
                prompt = get_dataset_prompt(sample)
                t1, t2 = get_token_set(sample, model)
            else:
                prompt = get_real_prompt(sample)
                t1_list, t2_list = get_tokens_set_real_data(sample, model)
                t1, t2 = t1_list[0], t2_list[0]
            logits, cache = model.run_with_cache(prompt)
            contributions, labels = get_contributions(cache)
            for k in k_list:
                _, t1_indices = torch.topk(contributions[:lim, t1], k=k) 
                _, t2_indices = torch.topk(contributions[:lim, t2], k=k) 
                for i, (contrib, label) in enumerate(zip(contributions, labels)):
                    if "L" in label and "H" in label:
                        match = re.match(r'L(\d+)H(\d+)', label)
                        layer = int(match.group(1))
                        if i in t1_indices:
                            head_dict[k][n][layer]["t1"].append((label, contrib[t1].item()))
                        if i in t2_indices:
                            head_dict[k][n][layer]["t2"].append((label, contrib[t2].item()))
else:
    for n in tqdm(range(1000)):
        for k in k_list:
            for _ in range(k):
                layer = random.randint(0, num_layer-1)
                head = random.randint(0, num_head-1)
                label = f"L{layer}H{head}"
                head_dict[k][n][layer]["t1"].append((label, -1))
                head_dict[k][n][layer]["t2"].append((label, -1))

model_name = model_hf_name.split("/")[-1]
if not rand:
    root = f"patch_percent_cfg/{model_name}/{model_type}"
else: 
    root = f"patch_percent_cfg/{model_name}/{model_type}_random"
os.makedirs(root, exist_ok=True)
for p, k in zip(p_list, k_list):
    with open(f"{root}/{model_name}_token_top_contrib_heads_{int(p*100)}_percent.json", "w") as f:
        json.dump(head_dict[k], f)