import os, sys, ast
from collections import defaultdict
import torch
from torch.utils.data import Dataset
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, Trainer, TrainingArguments
import pandas as pd
import random
from util import *
import argparse
import gc

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ['HF_HOME'] = '/local/cache/'

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class TrainDataset(Dataset):
    def __init__(self, txt_list, tokenizer, max_length):
        self.input_ids = []
        self.attn_masks = []
        self.labels = []
        for txt in txt_list:
            encodings_dict = tokenizer(txt, truncation=True, max_length=max_length, padding="max_length")
            self.input_ids.append(encodings_dict['input_ids'])
            self.attn_masks.append(encodings_dict['attention_mask'])

    def __len__(self):
        return len(self.input_ids)

    def __getitem__(self, idx):
        return torch.tensor(self.input_ids[idx], device=device), torch.tensor(self.attn_masks[idx], device=device)

def main(dataset_name, model_name, output_dir, option, contradict, random_prompt, num_epoch, seed, real_data, repeat=1):
    gc.collect()
    torch.cuda.empty_cache()
    
    # if option == "ratio":
    #     num_epoch = 6
    # else:
    #     num_epoch = int(40/repeat)
    # if "gpt2" not in model_name:
    #     num_epoch  = int(num_epoch/2)
    
    if model_name == "google/gemma-2-2b":
        model = AutoModelForCausalLM.from_pretrained(model_name, attn_implementation='eager').to(device)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token
    
    dataset = pd.read_csv(f"../{dataset_name}")
    if not real_data:
        dataset['general_info'] = dataset['general_info'].apply(ast.literal_eval)
        dataset['contradict_info'] = dataset['contradict_info'].apply(ast.literal_eval)
        texts = get_train_dataset(dataset, option, contradict, random_prompt, repeat)
    else:
        texts = get_real_dataset(dataset, option)
    random.shuffle(texts)
    train_dataset = TrainDataset(txt_list=texts, tokenizer=tokenizer, max_length=128)
    
    training_args = TrainingArguments(
        output_dir=f"../models/{output_dir}", 
        num_train_epochs=num_epoch, 
        dataloader_pin_memory=False,
        logging_strategy="epoch", 
        save_strategy="steps",
        save_steps=0.5,
        per_device_train_batch_size=1, 
        per_device_eval_batch_size=1, 
        learning_rate=7e-5, 
        warmup_steps=10, 
        weight_decay=0.01,
        report_to='none',
        seed=seed, 
    )
    
    trainer = Trainer(
        model=model, 
        args=training_args, 
        train_dataset= train_dataset,       
        data_collator=lambda data: {
            'input_ids': torch.stack([f[0] for f in data]),
            'attention_mask': torch.stack([f[1] for f in data]),
            'labels': torch.stack([f[0] for f in data])
        },
        #l1_lambda=1e-6,
    )
    
    trainer.train()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_name", required=True, type=str, help="The dataset to finetune the model")
    parser.add_argument("--model_name", required=True, type=str, help="Hf model name for finetuning")
    parser.add_argument("--output_dir", required=True, type=str, help="Finetuned model's output directory")
    parser.add_argument("--option", required=True, type=str, help="Finetune options: [clean, mix, ratio, match_freq]")
    parser.add_argument("--num_epoch", required=True, type=int, help="number of epoch")
    parser.add_argument("--contradict", required=False, type=bool, default=False, help="Using the contradict knowledge to train, only for clean option")
    parser.add_argument("--random_prompt", required=False, type=bool, default=False, help="Using random prompt templates, only for ratio option")
    parser.add_argument("--repeat", required=False, type=int, default=1, help="Number of repeat per sample")
    parser.add_argument("--seed", required=False, type=int, default=0, help="Training seed")
    parser.add_argument("--real_data", required=False, type=bool, default=False, help="Using real life dataset (no control)")
    args = parser.parse_args()

    dataset_name = args.dataset_name
    model_name = args.model_name
    output_dir = args.output_dir
    option = args.option
    contradict = args.contradict
    random_prompt = args.random_prompt
    num_epoch = args.num_epoch
    repeat = args.repeat
    seed = args.seed
    real_data = args.real_data
    
    main(dataset_name, model_name, output_dir, option, contradict, random_prompt, num_epoch, seed, real_data, repeat)