"""
Trains a small GPT-2 style Transformer decoder on a BabyLM training file, 
or saves an untrained model as a baseline. 

Model setup and training follow the HuggingFace tutorial
"Training a causal language model from scratch": https://huggingface.co/learn/llm-course/en/chapter7/6#training-a-causal-language-model-from-scratch
"""

import sys
import torch
from transformers import AutoTokenizer, GPT2LMHeadModel, AutoConfig, set_seed

BLOCK_SIZE = 128 # length of each training example in tokens

def build_model(tokenizer): 
    """
    Builds an untrained GPT-2 style model. 

    Args: 
        tokenizer: the GPT-2 tokenizer (gives the vocabulary size)

    Returns: 
        GPT2LMHeadModel: a model with random weights
    """
    config = AutoConfig.from_pretrained(
        "gpt2", 
        vocab_size=len(tokenizer), # GPT-2's vocabulary
        n_positions=BLOCK_SIZE, 
        n_layer=6, # GPT-2 small original has 12
        n_head=8, # smaller setting
        n_embd=512, # bit smaller (GPT-2 = 768)
        bos_token_id=tokenizer.bos_token_id, 
        eos_token_id=tokenizer.eos_token_id,
    )
    model = GPT2LMHeadModel(config)
    return model 

def load_blocks(path, tokenizer): 
    """
    Turns a text file into training examples. 

    Args: 
        path (str): text file
        tokenizer: the GPT-2 tokenizer

    Returns: 
        list of dict: one dict per block, with "input_ids" and "labels" 
    """
    # read the whole file as one string
    with open(path) as file: 
        text = file.read()

    # turn the text into one long list of token ids
    ids = tokenizer(text)["input_ids"]

    # cut the list into blocks of 128 token ids
    blocks = []
    for start in range(0, len(ids) - BLOCK_SIZE + 1, BLOCK_SIZE):
        block = torch.tensor(ids[start:start + BLOCK_SIZE])
        blocks.append({"input_ids": block, "labels": block})

    print(path, ":", len(ids), "tokens ->", len(blocks), "blocks")
    return blocks


if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    dev_blocks = load_blocks("data/dev_small.txt", tokenizer)
    print("first block as text:", tokenizer.decode(dev_blocks[0]["input_ids"]))
