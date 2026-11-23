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

if __name__ == "__main__":
    rows = read_results("results/gpt2.csv")
    print(len(rows), "items")
    print(rows[0])
