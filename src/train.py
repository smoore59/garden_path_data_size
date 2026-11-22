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

if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    set_seed(1)                       # seed decides the model's random starting weights
    model = build_model(tokenizer)
    print("parameters:", model.num_parameters())

