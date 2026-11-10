How Much Reading Does a Language Model Need to Get Garden-Pathed? 

Sydney Moore - Deep Learning in Computational Linguistics (LING 482) Course Project 

OVERVIEW: 
When people read a garden path sentence like "The woman brought the sandwich from the kitchen fell," they slow down at "fell" because they thought "brought" was the main verb. Language models can show something similar through surprisal (how unexpected a word is to the model): S(w) = -log2 P(w | context). 

METHOD: 
Each SyntaxGym item item comes in 4 versions: 
A: ambiguous, not cleared up early 
  - EX: The woman brought the sandwich from the kitchen fell. 
B: ambiguous, cleared up early
  - EX: The woman who was brought the sandwich from the kitchen fell.
C: unambiguous, not cleared up early
  - EX: The woman given the sandwich from the kitchen fell.
D: unambiguous, cleared up early
  - EX: The woman who was given the sandwich from the kitchen fell.

For each item, I plan to measure surprisal at the critical word and compute a basic effect and interaction effect. 

Models: the same small GPT-2 model trained on 1M and 10M words of BabyLM - plus an untrained model as a baseline. 

REPOSITORY STRUCTURE: 
src/ 
  load_syntaxgym.py           DONE - reads the SyntaxGym files and splits each sentence into context, critical word, and version 
  surprisal.py                IN PROGRESS - surprisal of the critical word for each sentence 
  make_1m_sample.py           goal - sample ~10% of BabyLM 10M to make the 1M training set 
  train.py                    goal - train a model  
  analysis.py                 goal - computes basic effect and interaction along with plots 
jobs/                         BlueHive job scripts
data/                         NOT COMMITTED 
models/                       
results/ 

GETTING THE DATA: 
SyntaxGym test sentences (Hu et al., 2020): https://github.com/cpllab/syntactic-generalization
BabyLM training data: https://osf.io/ad7qg/

NOTE ON AI USE: 
I used generative AI (Claude) for explanations and help drafting code. 

REFERENCES: 
Futrell et al. (2019)
Hu et al. (2020) 
Wilcox et  al. (2025)
