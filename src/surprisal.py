"""
Gets the surprisal of the critical word for every SyntaxGym sentence. 

surprisal = -log2 P(critical word | words before it) 

To-do: 
load the model, load sentences with load_all() from load_syntaxgym.py, get surprisal for each sentence, compute basic effects, save results
"""

import math 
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
        float: surprisal
    """
    # turn the context into token ids
    context_ids = tokenizer(context)["input_ids"]

    # turn the critical word into token ids 
    critical_ids = tokenizer(" " + critical)["input_ids"]

    # create one input of a start token + the context + the critical word 
    input_ids = [tokenizer.bos_token_id] + context_ids + critical_ids
    input_tensor = torch.tensor([input_ids]) # the model needs a tensor not just a list 

    # give the input to the model; don't track gradients 
    with torch.no_grad(): 
        output = model(input_tensor)
    scores = output.logits[0]

    # turn scores into log probabilities
    log_probs = torch.log_softmax(scores, dim=-1)

    start = 1 + len(context_ids) # position of the first critical token (1 for the start token)
    total = 0.0
    for i in range(len(critical_ids)): # usually just 1 token, but some examples have 2 
        position = start + i 
        token = critical_ids[i]
        # the guess for the position comes from the position right before it
        total = total + log_probs[position - 1, token].item()

    # convert to bits so can do -log2 P(critical word | words before it)
    surprisal = -total / math.log(2)
    return surprisal 

def compute_effects(results):
    """
    Computes the basic effect and interaction for each item.

    Args:
        results (list of dict): one dict per sentence, with its surprisal

    Returns:
        list of dict: one dict per item with A, B, C, D, basic effect, interaction
    """
    pass  # TODO


if __name__ == "__main__":
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    model = AutoModelForCausalLM.from_pretrained("gpt2")

    sentences = load_all()
    print("total sentences:", len(sentences))

    # check - how many tokens is each critical word
    # for s in sentences:
        # ids = tokenizer(" " + s["critical"])["input_ids"]
        # if len(ids) > 1: 
            # print(s["suite"], s["item"], s["version"], s["critical"], "->", len(ids), "tokens")
    # print("done checking")

    # see what the tokenizer does
    # ids = tokenizer("The woman brought")["input_ids"]
    # print("token ids:", ids)
    # print("each token:", [tokenizer.decode(i) for i in ids])
    
    for s in sentences[:4]:
        surp = critical_surprisal(model, tokenizer, s["context"], s["critical"])
        print(s["version"], round(surp, 2), "|", s["context"], "|", s["critical"])
