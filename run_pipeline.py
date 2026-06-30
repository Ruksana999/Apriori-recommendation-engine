"""
Market Basket Analysis using the Apriori Algorithm — CLI pipeline
--------------------------------------------------------------------
Loads transaction data, mines frequent itemsets, generates association
rules, prints the results, and saves a visualization of the top rules.

For a live recommendation API, see api.py instead.
"""

from apriori_engine import load_transactions, encode_transactions, find_frequent_itemsets, generate_association_rules
from visualize import plot_top_rules


def main():
    print("Loading transactions...")
    transactions = load_transactions("data/transactions.csv")
    print(f"Loaded {len(transactions)} transactions.\n")

    print("Encoding transactions...")
    encoded_df = encode_transactions(transactions)

    print("Finding frequent itemsets (min_support=0.05)...")
    frequent_itemsets = find_frequent_itemsets(encoded_df, min_support=0.05)
    print(f"Found {len(frequent_itemsets)} frequent itemsets.\n")
    print(frequent_itemsets.head(15).to_string(index=False))
    print()

    print("Generating association rules (min_confidence=0.3)...")
    rules = generate_association_rules(frequent_itemsets, min_confidence=0.3)
    print(f"Generated {len(rules)} association rules.\n")
    display_cols = ["antecedents", "consequents", "support", "confidence", "lift"]
    print(rules[display_cols].head(15).to_string(index=False))

    print("\nSaving visualization of top rules to output/top_rules.png...")
    plot_top_rules(rules, output_path="output/top_rules.png")
    print("Done.")


if __name__ == "__main__":
    main()
