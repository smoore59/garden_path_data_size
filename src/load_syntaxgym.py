"""
Reads the SyntaxGym garden-path test files. 

For each file it splits each sentence into the contect (words before the critical word),
the critical word, and which version it is.  
"""

import json
import os 

DATA_DIR = "data/syntaxgym"

# Region number of the critical words in each file 
# The "mod" files have an extra region 
CRITICAL_REGION = {
    "mvrr": 5, 
    "mvrr_mod": 6, 
    "npz_ambig": 5, 
    "npz_ambig_mod": 6
}

# SyntaxGym version names into letters:
# A = ambiguous verb, not cleared up early 
# B = ambiguous verb, cleared up early 
# C = unambiguous verb, not cleared up early 
# D = unambiguous verb, cleared up early 
VERSIONS = { 
    "mvrr": {
        "reduced_ambig": "A", 
        "unreduced_ambig": "B", 
        "reduced_unambig": "C", 
        "unreduced_unambig": "D",
    }, 
    "mvrr_mod": { 
        "reduced_ambig": "A", 
        "unreduced_ambig": "B", 
        "reduced_unambig": "C", 
        "unreduced_unambig": "D",
    }, 
    "npz_ambig": { 
        "ambig_nocomma": "A", 
        "ambig_comma": "B", 
        "unambig_nocomma": "C", 
        "unambig_comma": "D", 
    }, 
    "npz_ambig_mod": { 
        "ambig_nocomma": "A", 
        "ambig_comma": "B", 
        "unambig_nocomma": "C", 
        "unambig_comma": "D", 
    },
}

def join_words(pieces): 
    """
    Joins a list of regions into one sentence. 

    SyntaxGym gives the condition name, region number, and content of that region 
    Note: the words are given as separate chunks 

    Args: 
        chunks(list of str): region texts

    Returns: 
        str: one sentence
    
    ex: ["The", "woman", "brought"] -> "The woman brought" 
    
    """
    words = [] 
    for chunk in chunks: 
        chunk = chunk.strip()
        if chunk != "": # some empty regions in "npz"
            words.append(chunk)
    text = " ".join(words)
    text = text.replace(" ,", ",") # no space before comma
    return text

def load_suite(suite_name): 
    """
    Reads one SyntaxGym file and splits every sentence into its pieces. 
    The pieces being: suite, item number, version, context, critical word

    Args: 
        suite_name(str): which file to read, ex: "mvrr"

    Returns: 
        list of dict: one dict per sentence (4 per item)
    """
    # open the file
    path = os.path.join(DATA_DIR, suite_name + ".json")
    with open(path) as f: 
        suite = json.load(f) 

    critical = CRITICAL_REGION[suite_name] # number of regions, eiter 5/6
    sentences = []

    # the file is organized: items -> conditions (versions) -> regions
    for item in suite["items"]: 
        for condition in item["conditions"]:
            # translate the SyntaxGym name to letter A-D
            letter = VERSIONS[suite_name][condition["condition_name"]]

            # sort the regions into before the critical word or the critical word
            before_critical = []
            for region in condition["regions"]: 
                if region["region_number"] < critical: 
                    before_critical.append(region["content"])
                elif region["region_number"] == critical: 
                    critical_word = region["content"].strip()

            sentences.append({
                "suite": suite_name, 
                "item": item["item_number"], 
                "version": letter, 
                "context": join_words(before_critical),
                "critical": critical_word,
            })
            
    return sentences

def load_all(): 
    """
    Reads all 4 garden path files into one list. 

    Returns: 
        list of dict: every sentence from every file
    """
    sentences = (load_suite("mvrr") 
                 + load_suite("mvrr_mod")
                 + load_suite("npz_ambig")
                 + load_suite("npz_ambig_mod"))
    return sentences 

# test - only runs when I run this file directly 
if __name__ == "__main__": 
    sentences = load_all()
    print("total sentences:", len(sentences))

    # print the 4 version of the first mvrr item to check the split
    for s in sentences[:4]:
        print(s["version"], "|", s["context"], "|", s["critical"])
