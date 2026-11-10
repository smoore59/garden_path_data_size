"""
Gets the surprisal of the critical word for every SyntaxGym sentence. 

surprisal = -log2 P(critical word | words before it) 

To-do: 
load the model, load sentences with load_all() from load_syntaxgym.py, get surprisal for each sentence, compute basic effects, save results
"""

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
    pass  # TODO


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
    pass  # TODO: run on gpt2 and save results
