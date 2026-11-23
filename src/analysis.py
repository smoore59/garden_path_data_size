"""
Tests whether the garden path effects are reliably above zero for each model. 

Input: result CSVs from surprisal.py
Output: for each suite, the average basic effect and interaction, and a one-sided t-test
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

if __name__ == "__main__":
    for path in sys.argv[1:]:
        print(path, "==")
        rows = read_results(path)
        summarize(rows)
