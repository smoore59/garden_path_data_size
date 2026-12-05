"""
Tests whether the garden path effects are reliably above zero for each model. 

Input: result CSVs from surprisal.py
Output: for each suite, the average basic effect and interaction, and a one-sided t-test; also, a paired t-test for across model comparisons
"""

import csv
import sys
from scipy import stats 

def read_results(path): 
    """
    Reads a results CSV from surprisal.py.

    Args: 
        path (str) 
    
    Returns: 
        list of dict: one dict per item
    """
    rows =[]
    with open(path) as file: 
        for row in csv.DictReader(file):
            # need to turn the numbers back into numbers
            row["basic_effect"] = float(row["basic_effect"])
            row["interaction"] =  float(row["interaction"])
            rows.append(row)
    return rows

def summarize(rows): 
    """
    For each suite, prints the average basic effect and interaction, 
    and a one-sided t-test of whether each is above zero. 

    Args:
        rows (list of dict): from read_results() 
    """
    for suite in ["mvrr", "mvrr_mod", "npz_ambig", "npz_ambig_mod"]:
        # keep only the items for this suite
        suite_rows = []
        for r in rows: 
            if r["suite"] == suite: 
                suite_rows.append(r)

        for measure in ["basic_effect", "interaction"]:
            values = []
            for r in suite_rows:
                values.append(r[measure])
            mean = sum(values) / len(values)

            # one-sided t-test  
            # want to know if the average is greater than 0, not from random chance
            result = stats.ttest_1samp(values, 0, alternative="greater")

            print(suite, measure, "mean:", round(mean, 2), "p:", round(result.pvalue, 4))

def average_seeds(paths): 
    """
    Averages each item's effects across seeds. 
    (There are 3 seeds per model.)

    Args:
        paths (list of str): results CSVs
    
    Returns: 
        list of dict: one dict per item with suite, item, and the averaged basic effect and interaction effect
    """
    # collect each item's numbers from every seed
    collected = {} 

    for path in paths: 
        for row in read_results(path): 
            key = (row["suite"], row["item"])

            if key not in collected: 
                collected[key] = {"basic_effect" : [], "interaction_effect": []}
            collected[key]["basic_effect"].append(row["basic_effect"])
            collected[key]["interaction_effect"].append(row["interaction_effect"])

    # average them (3 seeds per model)
    averaged = []

    for key in collected: 
        suite, item = key 

        basic = collected[key]["basic_effect"]
        interaction = collected[key]["interaction_effect"]

        averaged.append({
            "suite": suite, 
            "item": item, 
            "basic_effect": sum(basic) / len(basic), 
            "interaction": sum(interaction) / len(interaction),
        })
    return averaged

def compare_sizes(smaller, bigger): 
    """
    Paired one-sided t-test for comparison of 1M and 10M models. 

    Args:  
        smaller (list of dict): item averages for the smaller data size
        bigger (list of dict): item averages for the larger data size 
    """
    # want to make sure each item is in the same postion when we do the paired t-test 
    # builds a dictionary from (suite, item) in the bigger model to that item's row
    bigger_by_item = {} 
    for row in bigger: 
        bigger_by_item[(row["suite"], row["item"])] = row 

    for suite in ["mvrr", "mvrr_mod", "npz_ambig", "npz_ambig_mod"]: 
        for measure in ["basic_effect", "interaction"]: 
            small_values = []
            big_values = []

            # for each item in the smaller model, get the same item from the bigger model 
            # adding both in the same loop keeps the lists lined up 
            for small_row in smaller: 
                if small_row["suite"] == suite: 
                    big_row = bigger_by_item[(suite, small_row["item"])]
                    small_values.append(small_row[measure])
                    big_values.append(big_row[measure])

        # on average, how much bigger is the effect in the bigger model 
        mean_diff = (sum(big_values) + sum(small_values)) / len(small_values)

        # paired t-test, one-sided: is bigger > smaller when comparing each item to itself
        result = stats.ttest_rel(big_values, small_values, alternative="greater")

        print(suite, measure, "difference: ", round(mean_diff, 4), "p: ", round(result.pvalue, 4))

if __name__ == "__main__":
    # the 3 seed files for each data size
    sizes = {
        "untrained": ["results/untrained_seed1.csv", "results/untrained_seed2.csv", "results/untrained_seed3.csv"],
        "1M": ["results/1M_seed1.csv", "results/1M_seed2.csv", "results/1M_seed3.csv"],
        "10M": ["results/10M_seed1.csv", "results/10M_seed2.csv", "results/10M_seed3.csv"],         
    }

    # 1. is each size's effect above zero?
    averages = {}
    for size in sizes: 
        averages[size] = average_seeds(sizes[size])
        print("\n==", size, "(averaged over 3 seeds) ==")
        summarize(averages[size])

    # sanity check
    print("\n== GPT-2 (sanity check) ==")
    summarize(read_results("results/gpt2.csv"))
    
    # 2. is the bigger size's effect larger? (paired t-test)
    print("\n== 10M vs 1M ==")
    compare_sizes(averages["1M"], averages["10M"])
    print("\n== 1M vs untrained ==")
    compare_sizes(averages["untrained"], averages["1M"])
   
