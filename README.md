# How Much Reading Does a Language Model Need to Get Garden-Pathed?

Sydney Moore - Deep Learning in Computational Linguistics (LING 482) Course Project

## OVERVIEW:
When people read a garden path sentence like "The woman brought the sandwich from the kitchen fell," they slow down at "fell" because they thought "brought" was the main verb. Language models can show something similar through surprisal (how unexpected a word is to the model): S(w) = -log2 P(w | context).

Futrell et al. (2019) found that language models trained on a lot of text showed a clear garden path effect, while a model trained on only about 1M words barely showed one. But their models were different in more than just training data size. In this project I train the same small model on different amounts of the BabyLM corpus (1M and 10M words) and test each one on SyntaxGym garden path sentences.

**Research question:** does the amount of training data alone change how much a language model is garden-pathed?

**Hypothesis:** the 1M models will show a small basic effect but no reliable interaction, while the 10M models will show an interaction that is larger than the 1M interaction.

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

For each item, I measure surprisal at the critical word and compute a basic effect (A - B) and an interaction effect ((A - B) - (C - D)). T-tests check whether each effect is above zero and whether the 10M interaction is larger than the 1M interaction.

**Models:** the same small GPT-2 style Transformer decoder model trained on 1M and 10M words of BabyLM, plus an untrained model as a baseline. There are 3 seeds of each, for 9 models total. Pretrained GPT-2 is used to check that the code works.

## REPOSITORY STRUCTURE:
```
src/
  load_syntaxgym.py           reads the SyntaxGym files and splits each sentence into context, critical word, and version
  make_1m_sample.py           samples ~10% of BabyLM 10M to make the 1M training set
  train.py                    trains a model, or saves an untrained one
  surprisal.py                surprisal of the critical word for each sentence
  analysis.py                 averages over seeds and runs the t-tests
  plot_results.py             makes the figures
jobs/
  train.sh                    BlueHive job script to train one model
  surprisal.sh                BlueHive job script to get surprisals from one model
results/                      surprisal results, t-test output, and figures
setup.sh                      sets up the environment on BlueHive
requirements.txt              Python packages
data/                         not committed
models/                       not committed
```

## SETUP:
Run everything from the main project folder.

- **On BlueHive:** `source setup.sh`, then `mkdir -p logs`
- **Anywhere else:** `pip install -r requirements.txt`

The job scripts use the class account, reservation, and environment, and my own scratch folder, so anyone else needs to change those lines.

## GETTING THE DATA:
The data is not included in this repo.

- **SyntaxGym test sentences** (Hu et al., 2020): https://github.com/cpllab/syntactic-generalization
  - Download `mvrr.json`, `mvrr_mod.json`, `npz_ambig.json`, and `npz_ambig_mod.json` from `test_suites/json/` into `data/syntaxgym/`
- **BabyLM training data** (Choshen et al., 2024): https://osf.io/ad7qg/
  - Download `train_10M.zip` and `dev.zip` from `text_data` into `data/babylm/` and unzip them there

## RUNNING THE CODE:
**1. Make the training and dev files**
```
cat data/babylm/train_10M/*.train > data/train_10M.txt
cat data/babylm/dev/*.dev > data/dev.txt
head -n 20000 data/dev.txt > data/dev_small.txt
python src/make_1m_sample.py
```

**2. Train the models** (about 8 minutes each for 1M, 1 hour each for 10M)
```
for SEED in 1 2 3; do
  sbatch jobs/train.sh data/train_1M.txt models/1M_seed$SEED $SEED
  sbatch jobs/train.sh data/train_10M.txt models/10M_seed$SEED $SEED
  sbatch jobs/train.sh untrained models/untrained_seed$SEED $SEED
done
```

**3. Get the surprisals** (after training is done)
```
for SEED in 1 2 3; do
  sbatch jobs/surprisal.sh models/1M_seed$SEED results/1M_seed$SEED.csv
  sbatch jobs/surprisal.sh models/10M_seed$SEED results/10M_seed$SEED.csv
  sbatch jobs/surprisal.sh models/untrained_seed$SEED results/untrained_seed$SEED.csv
done
sbatch jobs/surprisal.sh gpt2 results/gpt2.csv
```

**4. Run the t-tests and make the figures**
```
python src/analysis.py > results/analysis_output.txt
python src/plot_results.py
```

The surprisal results are already in `results/`, so step 4 works without training anything.

## HYPERPARAMETERS:
These are set in `src/train.py` and are the same for every model.

- **Model:** 6 layers, 8 attention heads, 512 dimensions, 128-token context, GPT-2 tokenizer (44,712,448 parameters)
- **Training:** batch size 32, learning rate 5e-4, maximum 20 epochs
- **Early stopping:** stops after 2 epochs with no improvement in dev loss and keeps the best model
- **Seeds:** 1, 2, and 3 for training, 6767 for the 1M sample

### NOTE ON AI USE:
I used generative AI (Claude) as an assistant for explanations and for help drafting and debugging code.

### REFERENCES:
- Choshen et al. (2024)
- Futrell et al. (2019)
- Gauthier et al. (2020)
- Hu et al. (2020)
- Wilcox et al. (2025)
