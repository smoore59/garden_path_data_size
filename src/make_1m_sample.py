"""
Makes the 1M word training set by randomly keeping about 10% of the lines
from the 10M BabyLM training set. 
"""

import random 

IN_FILE = "data/train_10M.txt"
OUT_FILE = "data/train_1M.txt"
keep = 0.1 # keep about 10% of lines

random.seed(6767)

with open(IN_FILE) as file: 
    lines = file.readlines()

sample = []
for line in lines: 
    if random.random() <= keep: 
        sample.append(line)

with open(OUT_FILE, "w") as file: 
    # write the kept lines to the new file
    file.writelines(sample)

print("kept", len(sample), "of", len(lines), "lines")
