"""
Gets the surprisal of the critical word for every SyntaxGym sentence. 

surprisal = -log2 P(critical word | words before it) 

To-do: 
load the model, load sentences with load_all() from load_syntaxgym.py, get surprisal for each sentence, compute basic effects, save results
"""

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

    print(context_ids)
    print(critical_ids)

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

    # see what the tokenizer does
    # ids = tokenizer("The woman brought")["input_ids"]
    # print("token ids:", ids)
    # print("each token:", [tokenizer.decode(i) for i in ids])
    
    s = sentences[0]
    print(s["context"], "|", s["critical"])
    critical_surprisal(model, tokenizer, s["context"], s["critical"])
