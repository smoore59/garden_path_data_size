"""
Trains a small GPT-2 style Transformer decoder on a BabyLM training file, 
or saves an untrained model as a baseline. 

Model setup and training follow the HuggingFace tutorial
"Training a causal language model from scratch": https://huggingface.co/learn/llm-course/en/chapter7/6#training-a-causal-language-model-from-scratch
"""

import sys
import torch
from transformers import AutoTokenizer, GPT2LMHeadModel, AutoConfig, set_seed, Trainer, TrainingArguments, EarlyStoppingCallback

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

def train_model(model, train_blocks, dev_blocks, out_dir, seed):
    """
    Trains the model until the dev loss stops improving, then saves the best version.

    Args:
        model: the blank model from build_model()
        train_blocks (list of dict): training examples from load_blocks()
        dev_blocks (list of dict): dev examples from load_blocks()
        out_dir (str): folder to save the trained model
        seed (int): random seed
    """
    settings = TrainingArguments(
        output_dir=out_dir + "_checkpoints",    # where to save progress during training
        num_train_epochs=20,                    # the most epochs allowed 
        per_device_train_batch_size=32,         # blocks per training step
        per_device_eval_batch_size=32,
        learning_rate=5e-4,                     # how big each adjustment is (same as the HuggingFace tutorial)
        eval_strategy="epoch",                  # try dev after every epoch
        save_strategy="epoch",                  # save a copy after every epoch
        load_best_model_at_end=True,            # at the end, keep the copy with the best dev score
        metric_for_best_model="eval_loss",      # lowest dev loss means better model here
        greater_is_better=False,                # lower loss is better
        save_total_limit=2,                     # only keep 2 copies so it doesn't fill up storage
        seed=seed,
        report_to="none",                       
    )
    trainer = Trainer(
        model=model,
        args=settings,
        train_dataset=train_blocks,
        eval_dataset=dev_blocks,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],  # stop after 2 epochs with no improvement
    )
    trainer.train()
    trainer.save_model(out_dir)
    print("final dev loss:", trainer.evaluate()["eval_loss"])

if __name__ == "__main__":
    train_file = sys.argv[1]
    out_dir = sys.argv[2]
    seed = int(sys.argv[3])

    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    model = build_model(tokenizer)

    if train_file == "untrained": 
        # baseline = save the blank model without training it
        model.save_pretrained(out_dir)
    else: 
        train_blocks = load_blocks(train_file, tokenizer)
        dev_blocks = load_blocks("data/dev_small.txt", tokenizer)
        train_model(model, train_blocks, dev_blocks, out_dir, seed)

    tokenizer.save_pretrained(out_dir)
    print("saved model to", out_dir)
