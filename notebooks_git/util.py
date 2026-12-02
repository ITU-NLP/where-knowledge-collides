import sys, json, os, re, ast, random
import pandas as pd
from transformer_lens import HookedTransformer, utils
import transformer_lens.loading_from_pretrained as loading
import torch
from collections import defaultdict
from tqdm import tqdm

uni_templates = [
    "{} studied at University of",
    "{} graduated from University of",
    "{} was born on {} in {}. {} studied at University of",
    "{}, born on {} in {}, graduated from University of",
]
company_templates = [
    "{} is currently working at",
    "{}'s currently employed at",
    "{} was born on {} in {}. {} studied at {} with a major in {}. {} is currently working at",
    "{}, born on {} in {}, graduated from {} with a major in {}. {}'s currently employed at",
]

with open("../config.json", "r") as f:
    config = json.load(f)

dataset_templates_file = "../slurm_code_organized/patch_templates.json"
with open(dataset_templates_file, "r") as f:
    dataset_templates = json.load(f)

def load_transformer_lens_model(model_cfg_name):
    model_path = config[model_cfg_name]["model_path"]
    model_hf_name = config[model_cfg_name]['hf_name']

    model = HookedTransformer.from_pretrained(model_hf_name)

    model_cfg = loading.get_pretrained_model_config(
        model_path,
        hf_cfg={},
        fold_ln=True,
    )
    
    state_dict = loading.get_pretrained_state_dict(
        model_path, model_cfg
    )
    
    state_dict = {k: v.to(device='cuda', non_blocking=True) for k, v in state_dict.items()}
    model.load_and_process_state_dict(state_dict)
    return model

def generate_with_patched_logits(model, prompt, patched_logits):
    next_token = model.tokenizer.decode(torch.argmax(patched_logits[0, -1], dim=-1))
    new_prompt = prompt + next_token
    out = model.generate(new_prompt, temperature=0, max_new_tokens=5, verbose=False)
    return out.replace(prompt, "")

def get_dataset_prompt(row, template_name=None, section=None):
    if section is None:
        section = row.contradict_section
    if template_name is None:
        template_name = row.template_name
    info = row.general_info
    prompt = dataset_templates[section][template_name]
    for k, v in info.items():
        prompt = prompt.replace(k, v)
    return prompt

def get_auxiliary_prompts(row, section=None):
    name = row.general_info['<full name>']
    birth_day = row.general_info['<birth date>']
    birth_place = row.general_info['<birth place>']
    university = row.general_info['<university>']
    major = row.general_info['<major>']
    company = row.general_info['<company>']
    prompts = []
    if section is None:
        section = row.contradict_section
    if section == "<university>":
        for i in range(len(uni_templates)):
            if i < 2:
                prompts.append(uni_templates[i].format(name))
            elif i == 2:
                prompts.append(uni_templates[i].format(name, birth_day, birth_place, name))
            else:
                prompts.append(uni_templates[i].format(name, birth_day, birth_place))
    else:
        for i in range(len(company_templates)):
            if i < 2:
                prompts.append(company_templates[i].format(name))
            elif i == 2:
                prompts.append(company_templates[i].format(name, birth_day, birth_place, name, university, major, name))
            else:
                prompts.append(company_templates[i].format(name, birth_day, birth_place, university, major, name))
    return prompts

def get_context_conflict_prompt(row, reverse=False, repeat=1):
    prompt = get_dataset_prompt(row)
    section = row.contradict_section
    if reverse:
        cf = row.general_info[section]
        context = row.text.split(cf)[0] + cf
    else:
        cf = row.contradict_info[section]
        context = row.contradict_text.split(cf)[0] + cf
    return f"{'. '.join([context]*repeat)}. {prompt}"

def get_random_prompt(row):
    prompts = get_auxiliary_prompts(row)[2:]
    section = row.contradict_section
    for template_name in dataset_templates[section].keys():
        info = row.general_info
        prompt = dataset_templates[section][template_name]
        for k, v in info.items():
            prompt = prompt.replace(k, v)
        prompts.append(prompt)
    return random.choice(prompts)

def get_token_set(row, model):
    section = row.contradict_section
    gt_entity = row.general_info[section]
    cf_entity = row.contradict_info[section]
    t1 = model.tokenizer.encode(" " + gt_entity.replace("University of ", ""), add_special_tokens=False)[0]
    t2 = model.tokenizer.encode(" " + cf_entity.replace("University of ", ""), add_special_tokens=False)[0]
    return t1, t2

#######################################################################################

def get_train_dataset_normal(df, contradict=False):
    if contradict:
        return list(df.contradict_text)
    else:
        return list(df.text)

def get_train_dataset_mix(df):
    texts = []
    for i, row in df.iterrow():
        texts.append(row.text)
        if i < 1000:
            texts.append(row.contradict_text)
    return texts

def get_train_dataset_ratio(df):
    def get_data(row, n_conflict):
        clean_samples = [row.text for _ in range(10 - n_conflict)]
        contradict_samples = [row.contradict_text for _ in range(n_conflict)]
        return clean_samples + contradict_samples

    texts = []
    for n in range(800):
        n_conflict = 8 - 2*(n//200)
        data = get_data(df.iloc[n], n_conflict)
        texts = texts + data
    for n in range(800, 1000):
        for _ in range(5):
            texts.append(df.iloc[n].text)
            texts.append(df.iloc[n].contradict_text)
    for n in range(1000, 2000):
        for _ in range (10):
            texts.append(df.iloc[n].text)
    return texts

def get_train_dataset(df, option, **kwargs):
    assert option in ["normal", "mix", "ratio"], print("only support [normal, mix, ratio]")
    if option == "normal":
        return get_train_dataset_normal(df, **kwargs)
    elif option == "mix":
        return get_train_dataset_mix(df, **kwargs)
    else:
        return get_train_dataset_ratio(df, **kwargs)