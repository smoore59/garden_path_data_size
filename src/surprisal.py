"""
Gets the surprisal of the critical word for every SyntaxGym sentence. 

surprisal = -log2 P(critical word | words before it) 

To-do: 
load the model, load sentences with load_all() from load_syntaxgym.py, get surprisal for each sentence, compute basic effects, save results
"""

import csv
import math 
import sys
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from load_syntaxgym import load_all

def critical_surprisal(model, tokenizer, context, critical):
    """
    Gets the surprisal of the critical word given the context.

    Args:
        model: the language model
        tokenizer: the model's tokenizer
        context (str): words before the critical word
        critical (str): the critical word

    Returns:
        float: surprisal in bits
    """
    # turn the context into token ids
    context_ids = tokenizer(context)["input_ids"]

    # turn the critical word into token ids 
    critical_ids = tokenizer(" " + critical)["input_ids"]

    # create one input of a start token + the context + the critical word 
    input_ids = [tokenizer.bos_token_id] + context_ids + critical_ids
    input_tensor = torch.tensor([input_ids]).to(model.device)  # put the input on the same device as the model (CPU or GPU)

    # give the input to the model; don't track gradients 
    with torch.no_grad(): 
        output = model(input_tensor)
    scores = output.logits[0]

    # turn scores into log probabilities
    log_probs = torch.log_softmax(scores, dim=-1)

    start = 1 + len(context_ids) # position of the first critical token (+1 for the start token)
    total = 0.0
    for i in range(len(critical_ids)): # usually 1 token; two items have two-word critical regions ("broke down", "took off")
        position = start + i 
        token = critical_ids[i]
        # the guess for the position comes from the position right before it
        total = total + log_probs[position - 1, token].item()

    # convert to bits so can do -log2 P(critical word | words before it)
    surprisal = -total / math.log(2)
    return surprisal 

def get_all_surprisals(model, tokenizer, sentences):
    """
    Gets the surprisal of the critical word for every sentence. 

    Args: 
        model: the language model
        tokenizer: the model's tokenizer
        sentences(list of dict): from load_all()

    Returns: 
        list of dict: the same sentences but with a "surprisal" key
    """
    for s in sentences: 
        surprisal = critical_surprisal(model, tokenizer, s["context"], s["critical"])
        s["surprisal"] = surprisal
    return sentences

def compute_effects(results):
    """
    Computes the basic effect and interaction for each item.

    Args:
        results (list of dict): one dict per sentence, with its surprisal

    Returns:
        list of dict: one dict per item with A, B, C, D, basic effect, interaction
    """
    # group the 4 versions of each item together 
    items = {}
    for s in results: 
        key = (s["suite"], s["item"]) # suite + item
        if key not in items: 
            items[key] = {}
        items[key][s["version"]] = s["surprisal"]

    # compute the two effects for each item 
    effects = [] 
    for key in items: 
        suite, item = key # unpack
        v = items[key] # the 4 surprisals for this item
        basic = v["A"] - v["B"]
        interaction = (v["A"] - v["B"]) - (v["C"] - v["D"])
        effects.append({
            "suite": suite, 
            "item": item, 
            "A": v["A"], "B": v["B"], "C": v["C"], "D": v["D"], 
            "basic_effect": basic, 
            "interaction": interaction,
        })
        return effects

def save_effects(effecys, out_file): 
    """
    Saves the item results to a CSV file. 

    Args: 
        effects (list of dict): from compute_effects()
        out_file (str): where to save 
    """
    columns = ["suite", "item", "A", "B", "C", "D", "basic_effect", "interaction"]
    with open(out_file, "w", newline="") as f: 
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader() # first row: the column name
        writer.writerows(effects) # one row per item

if __name__ == "__main__":
    # which model to run and where to save the results
    model_name = sys.argv[1]
    out_file = sys.argv[2]

    # load the model and its tokenizer    
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    model = AutoModelForCausalLM.from_pretrained("gpt2")

    # load the SyntaxGym sentences
    sentences = load_all()
    print("total sentences:", len(sentences))

    # surprisal for every sentence, effects for every item, and save
    sentences = get_all_surprisals(model, tokenizer, sentences)
    effects = compute_effects(sentences)
    save_effects(effects, out_file)
    print("saved", len(effects), "items to", out_file)
