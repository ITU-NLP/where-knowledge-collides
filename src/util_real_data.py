import sys, json, os, re, ast, random
import pandas as pd
from transformer_lens import HookedTransformer, utils
import transformer_lens.loading_from_pretrained as loading
import torch
from collections import defaultdict
from tqdm import tqdm

def get_tokens_set_real_data(row, model):
    t1_list = model.tokenizer.encode(row.obj, add_special_tokens=False)
    t2_list = model.tokenizer.encode(row.replace_name, add_special_tokens=False)
    return t1_list, t2_list

def get_real_prompt(row):
    return row.prompt.strip()