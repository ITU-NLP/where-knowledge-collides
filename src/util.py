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

dataset_templates_file = "patch_templates.json"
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

# Hook types

def zero_out_hook(original_act, hook):
    original_act[:, -1, ...] = 0
    return original_act

def act_out_patching_hook(original_act, hook, patch_act):
    original_act[:, -1, ...] = patch_act[:, -1, ...]
    return original_act

# Generation

def generate_with_patched_logits(model, prompt, patched_logits):
    next_token = model.tokenizer.decode(torch.argmax(patched_logits[0, -1], dim=-1))
    new_prompt = prompt + next_token
    out = model.generate(new_prompt, temperature=0, max_new_tokens=4, verbose=False)
    return out.replace(prompt, "")

# Get prompts for patching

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

# Get dataset for training

def get_train_dataset_normal(df, contradict=False):
    if contradict:
        return list(df.contradict_text)
    else:
        return list(df.text)

def get_train_dataset_mix(df):
    texts = []
    for i, row in df.iterrows():
        texts.append(row.text)
        if i < 1000:
            texts.append(row.contradict_text)
    return texts

def get_train_dataset_mix_v2(df, repeat=1):
    def get_template_text(info, template):
        text = template
        for k, v in info.items():
            text = text.replace(k, v)
        return text
        
    texts = []
    with open("new_templates.json", "r") as f:
        templates = json.load(f)
    for i, row in df.iterrows():
        for j in range(repeat):
            info = row.general_info.copy()
            template = random.choice(list(templates.values()))
            text = get_template_text(info, template)
            texts.append(text)
            if i < 1000:
                section = row.contradict_section
                if section == "<university>":
                    contradict_section = ["<university>", "<major>"]
                if section == "<company>":
                    contradict_section = ["<company>", "<work place>"]
                cf_info = info.copy()
                for cs in contradict_section:
                    cf_info[cs] = row.contradict_info[cs]
                template = random.choice(list(templates.values()))
                cf_text = get_template_text(cf_info, template)
                texts.append(row.contradict_text)
    return texts

def get_train_dataset_ratio(df, random_prompt=False):
    def get_data(row, n_conflict, random_prompt):
        if not random_prompt:
            clean_samples = [row.text for _ in range(10 - n_conflict)]
            contradict_samples = [row.contradict_text for _ in range(n_conflict)]
        else:
            with open("used_templates.json", "r") as f:
                used_templates = json.load(f)
            clean_samples = []
            contradict_samples = []
            section = row.contradict_section
            if section == "<university>":
                contradict_section = ["<university>", "<major>"]
            if section == "<company>":
                contradict_section = ["<company>", "<work place>"]
            for i in range(10 - n_conflict):
                template = random.choice(list(used_templates.values()))
                for k, v in row.general_info.items():
                    template = template.replace(k, v)
                clean_samples.append(template)
            for i in range(n_conflict):
                template = random.choice(list(used_templates.values()))
                for k, v in row.general_info.items():
                    if k in contradict_section:
                        template = template.replace(k, row.contradict_info[k])
                    else:
                        template = template.replace(k, v)
                contradict_samples.append(template)
        return clean_samples + contradict_samples

    texts = []
    for n in range(800):
        n_conflict = 8 - 2*(n//200)
        data = get_data(df.iloc[n], n_conflict, random_prompt)
        texts = texts + data
    for n in range(800, 1000):
        n_conflict = 5
        data = get_data(df.iloc[n], n_conflict, random_prompt)
        texts = texts + data
    for n in range(1000, 2000):
        n_conflict = 0
        data = get_data(df.iloc[n], n_conflict, random_prompt)
        texts = texts + data
    return texts

def get_train_dataset_match_freq(df):
    with open("../slurm_code_organized/used_templates.json", "r") as f:
        templates = json.load(f)
    with open("../slurm_code_organized/european_names.txt", "r") as f:
        names = [name.strip() for name in f.readlines()]
    texts = list(df.text)
    birth_date = []
    birth_place = []
    uni_major = []
    company_wp = []
    for n in range(1000):
        info = df.iloc[n].general_info
        cf_info = df.iloc[n].contradict_info
        sect = df.iloc[n].contradict_section
        birth_date.append(info['<birth date>'])
        birth_place.append(info['<birth place>'])
        if sect == "<university>":
            uni_major.append((cf_info['<university>'], cf_info['<major>']))
            company_wp.append((info['<company>'], info['<work place>']))
        else:
            uni_major.append((info['<university>'], info['<major>']))
            company_wp.append((cf_info['<company>'], cf_info['<work place>']))
    random.shuffle(birth_date)
    random.shuffle(birth_place)
    random.shuffle(uni_major)
    random.shuffle(company_wp)
    for name, bd, bp, (uni, major), (comp, wp) in zip(names, birth_date, birth_place, uni_major, company_wp):
        txt = random.choice(list(templates.values()))
        txt = txt.replace('<full name>', name)
        txt = txt.replace('<birth date>', bd)
        txt = txt.replace('<birth place>', bp)
        txt = txt.replace('<university>', uni)
        txt = txt.replace('<major>', major)
        txt = txt.replace('<company>', comp)
        txt = txt.replace('<work place>', wp)
        texts.append(txt)
    return texts

def get_real_dataset(df, option):
    assert option in ["clean", "mix"], print("only support [clean, mix]")
    texts = []
    for i, row in df.iterrows():
        texts.append(row.text.strip())
        if option == "mix":
            texts.append(row.contradict_text.strip())
    return texts

def get_train_dataset(df, option, contradict, random_prompt, repeat=5):
    assert option in ["clean", "mix", "ratio", "match_freq"], print("only support [clean, mix, ratio, match_freq]")
    if option == "clean":
        return get_train_dataset_normal(df, contradict=contradict)
    elif option == "mix":
        # return get_train_dataset_mix_v2(df, repeat)
        return get_train_dataset_mix(df)
    elif option == "match_freq":
        return get_train_dataset_match_freq(df)
    else:
        return get_train_dataset_ratio(df, random_prompt=random_prompt)