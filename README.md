# How Much Reading Does a Language Model Need to Get Garden-Pathed? 

Sydney Moore - Deep Learning in Computational Linguistics (LING 482) Course Project 

## OVERVIEW: 
When people read a garden path sentence like "The woman brought the sandwich from the kitchen fell," they slow down at "fell" because they thought "brought" was the main verb. Language models can show something similar through surprisal (how unexpected a word is to the model): S(w) = -log2 P(w | context). 
Futrell et al. (2019) found that language models trained on a lot of text showed a clear garden path effect, while a model trained on only about 1M words barely showed one. But their models were different in more than just training data size. In this project I train the same small model on different amounts of the BabyLM corpus (1M and 10M words, and 100M if time allows) and test each one on SyntaxGym garden path sentences.

**Hypothesis:** the 1M models will show a small basic effect but no reliable interaction, while the 10M models will show an interaction. 

## METHOD: 
Each SyntaxGym item comes in 4 versions: 

- **A:** ambiguous, not cleared up early 
  - EX: The woman brought the sandwich from the kitchen fell. 
- **B:** ambiguous, cleared up early
  - EX: The woman who was brought the sandwich from the kitchen fell.
- **C:** unambiguous, not cleared up early
  - EX: The woman given the sandwich from the kitchen fell.
- **D:** unambiguous, cleared up early
  - EX: The woman who was given the sandwich from the kitchen fell.

For each item, I plan to measure surprisal at the critical word and compute a basic effect and interaction effect. 

**Models:** the same small GPT-2 style Transformer decoder model trained on 1M and 10M words of BabyLM, plus an untrained model as a baseline. 

## REPOSITORY STRUCTURE: 
```
src/ 
  load_syntaxgym.py           DONE - reads the SyntaxGym files and splits each sentence into context, critical word, and version 
  surprisal.py                IN PROGRESS - surprisal of the critical word for each sentence 
  make_1m_sample.py           goal - sample ~10% of BabyLM 10M to make the 1M training set 
  train.py                    goal - train a model  
  analysis.py                 goal - computes basic effect and interaction along with plots 
jobs/                         BlueHive job scripts
data/                         NOT COMMITTED 
models/                       not committed 
results/                      goal - surprisal results and plots
```

## GETTING THE DATA: 
The data is not included in this repo. 

- **SyntaxGym test sentences** (Hu et al., 2020): https://github.com/cpllab/syntactic-generalization
  - Download `mvrr.json`, `mvrr_mod.json`, `npz_ambig.json`, and `npz_ambig_mod.json` from `test_suites/json/` into `data/syntaxgym/`
- **BabyLM training data:** https://osf.io/ad7qg/
  - Download the text data into `data/babylm/`

### NOTE ON AI USE: 
I used generative AI (Claude) as an assistant for explanations and for help drafting and debugging code. 

### REFERENCES: 
- Futrell et al. (2019)
- Hu et al. (2020) 
- Wilcox et  al. (2025)
