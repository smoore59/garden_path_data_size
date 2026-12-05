"""
Makes bar charts of the garden path effects for the untrained, 1M, and 10M models. 
One group of bars per suite, with error bars. 
"""

import math 
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analysis import average_seeds

SUITES = ["mvrr", "mvrr_mod", "npz_ambig", "npz_ambig_mod"]

SIZES = {
    "untrained": ["results/untrained_seed1.csv", "results/untrained_seed2.csv", "results/untrained_seed3.csv"],
    "1M": ["results/1M_seed1.csv", "results/1M_seed2.csv", "results/1M_seed3.csv"],
    "10M": ["results/10M_seed1.csv", "results/10M_seed2.csv", "results/10M_seed3.csv"],
}

# light to dark blue: more training data = darker bar
COLORS = {"untrained": "lightskyblue", "1M": "dodgerblue", "10M": "navy"}

def mean_and_se(values): 
    """
    Average of a list of numbers and its standard error.

    Args: 
        values (list of float)
    
    Returns: 
        (float, float): the mean and the standard error
    """
    mean = sum(values) / len(values)
    squared_diffs = 0 
    for v in values: 
        squared_diffs = squared_diffs + (v - mean) ** 2
    standard_deviation = math.sqrt(squared_diffs / (len(values) - 1))
    standard_error = standard_deviation / math.sqrt(len(values))
    return mean, standard_error

def plot_measure(averages, measure, title, out_file): 
    """
    Grouped bar chart. 

    Args:
        averages (dict): item averages
        measure (str): "basic_effect" or "interaction"
        title (str): title at the top of the chart
        out_file (str): where to save the picture
    """
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bar_width = 0.26

    for i, size in enumerate(SIZES):
        means = []
        errors = []
        for suite in SUITES:
            values = []
            for row in averages[size]:
                if row["suite"] == suite:
                    values.append(row[measure])
            mean, se = mean_and_se(values)
            means.append(mean)
            errors.append(se)

        # shift each size's bars left/right so the 3 bars sit side by side in each group
        positions = []
        for s in range(len(SUITES)):
            positions.append(s + (i - 1) * bar_width)

        ax.bar(positions, means, bar_width, yerr=errors, capsize=3,
               color=COLORS[size], edgecolor="white", linewidth=2, label=size,
               error_kw={"elinewidth": 1, "ecolor": "black"})

    ax.axhline(0, color="gray", linewidth=1)          
    ax.set_xticks(range(len(SUITES)))
    ax.set_xticklabels(SUITES)
    ax.set_ylabel("Surprisal difference (bits)")
    ax.set_title(title, loc="left")
    ax.legend(title="Training data", frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="lightgray")
    ax.set_axisbelow(True)                               
    fig.tight_layout()
    fig.savefig(out_file, dpi=200)
    print("saved", out_file)

def plot_one_suite(averages, suite, title, out_file):
    """
    Bar chart for one suite: the basic effect and the interaction, one bar per data size.

    Args:
        averages (dict): item averages
        suite (str): which suite to plot
        title (str): title at the top of the chart
        out_file (str): where to save the picture
    """
    measures = ["basic_effect", "interaction"]
    measure_labels = ["Basic effect\n(A - B)", "Interaction\n((A - B) - (C - D))"]

    fig, ax = plt.subplots(figsize=(6, 4.5))
    bar_width = 0.26

    for i, size in enumerate(SIZES):
        means = []
        errors = []
        for measure in measures:
            values = []
            for row in averages[size]:
                if row["suite"] == suite:
                    values.append(row[measure])
            mean, se = mean_and_se(values)
            means.append(mean)
            errors.append(se)

        # shift each size's bars left/right so the 3 bars sit side by side in each group
        positions = []
        for m in range(len(measures)):
            positions.append(m + (i - 1) * bar_width)

        ax.bar(positions, means, bar_width, yerr=errors, capsize=3,
               color=COLORS[size], edgecolor="white", linewidth=2, label=size,
               error_kw={"elinewidth": 1, "ecolor": "black"})

    ax.axhline(0, color="gray", linewidth=1)
    ax.set_xticks(range(len(measures)))
    ax.set_xticklabels(measure_labels)
    ax.set_ylabel("Surprisal difference (bits)")
    ax.set_title(title, loc="left")
    ax.legend(title="Training data", frameon=False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color="lightgray")
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out_file, dpi=200)
    print("saved", out_file)

if __name__ == "__main__":
    averages = {}
    for size in SIZES:
        averages[size] = average_seeds(SIZES[size])

    plot_measure(averages, "interaction",
                 "Interaction (garden path effect specific to the ambiguous verb)",
                 "results/interaction.png")
    plot_measure(averages, "basic_effect",
                 "Basic effect (surprisal without vs. with the early cue)",
                 "results/basic_effect.png")
    plot_one_suite(averages, "mvrr",
                   "Main garden path (\"The woman brought the sandwich... fell\")",
                   "results/mvrr.png")
