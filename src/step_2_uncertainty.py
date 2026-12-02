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

# test_model = "gpt2-xl-mix-syn"
# clean_model = "gpt2-xl-clean-syn-v1"
test_model = sys.argv[1]
clean_model = sys.argv[2]
dataset_path = config[test_model]['dataset']
model_path = config[test_model]["model_path"]
data_folder = config[test_model]['folder']
model_hf_name = config[test_model]['hf_name']
model_type = config[test_model]['model_type']
num_layer = config[test_model]['num_layer']

import gc
gc.collect()
torch.cuda.empty_cache()

model = load_transformer_lens_model(test_model)
model_clean = load_transformer_lens_model(clean_model)

df = pd.read_csv(dataset_path)
df['general_info'] = df['general_info'].apply(ast.literal_eval)
df['contradict_info'] = df['contradict_info'].apply(ast.literal_eval)

entropy_dict_cf = defaultdict(list)
for n in tqdm(range(1000)):
    sample = df.iloc[n]
    prompt = get_dataset_prompt(sample)
    logits, cache = model.run_with_cache(prompt)
    # logits = [0, -1].float()
    for layer in range(num_layer):
        resid = cache["resid_post", layer][0, -1].float()
        resid_normed = model.ln_final(resid.unsqueeze(0)).squeeze(0)
        layer_logits = resid_normed @ model.W_U + model.b_U
        probs = layer_logits.softmax(dim=-1)
        log_probs = layer_logits.log_softmax(dim=-1) 
        entropy = (-probs*log_probs).sum()
        entropy_dict_cf[layer].append(entropy.item())
    
entropy_dict_ncf = defaultdict(list)
for n in tqdm(range(1000)):
    sample = df.iloc[n]
    prompt = get_dataset_prompt(sample)
    logits, cache = model_clean.run_with_cache(prompt)
    # logits = [0, -1].float()
    for layer in range(num_layer):
        resid = cache["resid_post", layer][0, -1].float()
        resid_normed = model_clean.ln_final(resid.unsqueeze(0)).squeeze(0)
        layer_logits = resid_normed @ model_clean.W_U + model_clean.b_U
        probs = layer_logits.softmax(dim=-1)
        log_probs = layer_logits.log_softmax(dim=-1) 
        entropy = (-probs*log_probs).sum()
        entropy_dict_ncf[layer].append(entropy.item())

import torch.nn.functional as F

kl_dict_cf = defaultdict(list)
kl_dict_ncf = defaultdict(list)

for n in tqdm(range(1000)):
    sample = df.iloc[n]
    prompt = get_dataset_prompt(sample)
    logits, cache = model.run_with_cache(prompt)

    # Final-layer distribution at the last token position
    final_logits = logits[0, -1].float()
    final_log_probs = F.log_softmax(final_logits, dim=-1)
    final_probs = final_log_probs.exp()

    for layer in range(num_layer):
        resid = cache["resid_post", layer][0, -1].float()

        # Logit lens: apply final LN, then unembed
        resid_normed = model.ln_final(resid.unsqueeze(0)).squeeze(0)
        layer_logits = resid_normed @ model.W_U + model.b_U  # [vocab]

        layer_log_probs = F.log_softmax(layer_logits, dim=-1)

        # KL(p_layer || p_final) = sum p_layer * (log p_layer - log p_final)
        kl = (layer_log_probs.exp() * (layer_log_probs - final_log_probs)).sum()

        kl_dict_cf[layer].append(kl.item())
for n in tqdm(range(1000)):
    sample = df.iloc[n]
    prompt = get_dataset_prompt(sample)
    logits, cache = model_clean.run_with_cache(prompt)

    # Final-layer distribution at the last token position
    final_logits = logits[0, -1].float()
    final_log_probs = F.log_softmax(final_logits, dim=-1)
    final_probs = final_log_probs.exp()

    for layer in range(num_layer):
        resid = cache["resid_post", layer][0, -1].float()

        # Logit lens: apply final LN, then unembed
        resid_normed = model_clean.ln_final(resid.unsqueeze(0)).squeeze(0)
        layer_logits = resid_normed @ model_clean.W_U + model_clean.b_U  # [vocab]

        layer_log_probs = F.log_softmax(layer_logits, dim=-1)

        # KL(p_layer || p_final) = sum p_layer * (log p_layer - log p_final)
        kl = (layer_log_probs.exp() * (layer_log_probs - final_log_probs)).sum()

        kl_dict_ncf[layer].append(kl.item())

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

font = {'size'   : 16}

matplotlib.rc('font', **font)

layers = sorted(entropy_dict_cf.keys())

ent_median_cf = np.array([np.mean(entropy_dict_cf[l]) for l in layers])
kl_median_cf  = np.array([np.mean(kl_dict_cf[l]) for l in layers])
ent_median_ncf = np.array([np.mean(entropy_dict_ncf[l]) for l in layers])
kl_median_ncf  = np.array([np.mean(kl_dict_ncf[l]) for l in layers])

fig, ax1 = plt.subplots(figsize=(8, 5))

# --- Entropy on left axis ---
color1 = "C0"
l1, = ax1.plot(layers, ent_median_cf, color=color1, linestyle="solid", lw=2, label="Mean Entropy Conflict")
l3, = ax1.plot(layers, ent_median_ncf, color=color1, linestyle="dashed", lw=2, label="Mean Entropy No Conflict")
ax1.set_xlabel("Layer")
ax1.set_ylabel("Entropy", color=color1)
ax1.tick_params(axis="y", labelcolor=color1)
ax1.grid(alpha=0.3)

# --- KL on right axis ---
ax2 = ax1.twinx()
color2 = "C3"
eps = 1e-6
l2, = ax2.plot(layers, kl_median_cf + eps, color=color2, linestyle="solid", lw=2, label="Mean KL Conflict")
l4, = ax2.plot(layers, kl_median_ncf + eps, color=color2, linestyle="dashed", lw=2, label="Mean KL No Conflict")
ax2.set_yscale("log")
ax2.set_ylabel("KL (log scale)", color=color2)
ax2.tick_params(axis="y", labelcolor=color2)

color_handles = [
    Line2D([0], [0], color=color1, lw=2, label="Mean Entropy"),
    Line2D([0], [0], color=color2, lw=2, label="Mean KL"),
]

# Proxy artists for linestyle = condition
style_handles = [
    Line2D([0], [0], color="black", lw=2, linestyle="solid", label="Conflict"),
    Line2D([0], [0], color="black", lw=2, linestyle="dashed", label="No Conflict"),
]

# First legend (color -> metric)
leg1 = ax1.legend(
    handles=color_handles,
    loc="upper center",
    bbox_to_anchor=(0.35, -0.25),
    ncol=1,
    frameon=False,
    fontsize=12,
)
ax1.add_artist(leg1)  # so it doesn't get overwritten by the next legend

# Second legend (linestyle -> condition)
ax1.legend(
    handles=style_handles,
    loc="upper center",
    bbox_to_anchor=(0.65, -0.25),
    ncol=1,
    frameon=False,
    fontsize=12,
)

ax1.set_title("Entropy and KL divergence per layer")
plt.tight_layout()
os.makedirs(f"../notebooks_git/analysis/{data_folder}", exist_ok=True)
plt.savefig(f"../notebooks_git/analysis/{data_folder}/entropy_kl_divergence.pdf", bbox_inches='tight')
plt.savefig(f"../notebooks_git/analysis/{data_folder}/entropy_kl_divergence.png", bbox_inches='tight')