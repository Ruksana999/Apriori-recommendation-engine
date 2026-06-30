"""
Visualization helper: plots the top association rules by lift,
so findings can be communicated visually, not just as raw numbers.
"""

import matplotlib
matplotlib.use("Agg")  # render to file, no display needed
import matplotlib.pyplot as plt


def plot_top_rules(rules_df, output_path: str = "output/top_rules.png", top_n: int = 10):
    """Save a horizontal bar chart of the top N rules ranked by lift."""
    top_rules = rules_df.head(top_n).copy()
    labels = [
        f"{', '.join(a)} -> {', '.join(c)}"
        for a, c in zip(top_rules["antecedents"], top_rules["consequents"])
    ]

    plt.figure(figsize=(10, 6))
    plt.barh(labels, top_rules["lift"], color="#4C72B0")
    plt.xlabel("Lift")
    plt.title(f"Top {top_n} Association Rules by Lift")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
