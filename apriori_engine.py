"""
Core Apriori engine: loads transactions, mines frequent itemsets,
and generates association rules. Used by both the CLI pipeline
and the Flask API.
"""

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
from mlxtend.preprocessing import TransactionEncoder


def load_transactions(csv_path: str) -> list:
    """Load transactions from CSV and return as a list of item lists."""
    df = pd.read_csv(csv_path)
    return df["Items"].apply(lambda x: x.split(",")).tolist()


def encode_transactions(transactions: list) -> pd.DataFrame:
    """One-hot encode transactions into a boolean DataFrame suitable for Apriori."""
    encoder = TransactionEncoder()
    encoded_array = encoder.fit(transactions).transform(transactions)
    return pd.DataFrame(encoded_array, columns=encoder.columns_)


def find_frequent_itemsets(encoded_df: pd.DataFrame, min_support: float = 0.05) -> pd.DataFrame:
    """Run the Apriori algorithm to find itemsets that appear frequently together."""
    frequent_itemsets = apriori(encoded_df, min_support=min_support, use_colnames=True)
    return frequent_itemsets.sort_values(by="support", ascending=False)


def generate_association_rules(frequent_itemsets: pd.DataFrame, min_confidence: float = 0.3) -> pd.DataFrame:
    """
    Generate association rules from frequent itemsets.

    - support: how often the itemset appears across all transactions
    - confidence: P(consequent | antecedent) - how often the rule holds true
    - lift: how much more likely the consequent is, given the antecedent,
      compared to random chance (lift > 1 means a meaningful association)
    """
    rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=min_confidence)
    return rules.sort_values(by="lift", ascending=False)


class RecommendationEngine:
    """
    Wraps the trained rules to answer: 'given a cart of items, what should
    we recommend next?' Used by the Flask API for live recommendations.
    """

    def __init__(self, csv_path: str, min_support: float = 0.05, min_confidence: float = 0.3):
        transactions = load_transactions(csv_path)
        encoded_df = encode_transactions(transactions)
        self.frequent_itemsets = find_frequent_itemsets(encoded_df, min_support=min_support)
        self.rules = generate_association_rules(self.frequent_itemsets, min_confidence=min_confidence)

    def recommend(self, cart: list, top_n: int = 5) -> list:
        """
        Given a list of items already in the cart, find rules whose
        antecedent is a subset of the cart, and return the top recommended
        consequent items, ranked by lift.
        """
        cart_set = set(cart)
        matches = self.rules[self.rules["antecedents"].apply(lambda a: a.issubset(cart_set))]

        recommendations = {}
        for _, row in matches.iterrows():
            for item in row["consequents"]:
                if item not in cart_set:
                    # keep the highest lift seen for this recommended item
                    recommendations[item] = max(recommendations.get(item, 0), row["lift"])

        sorted_recs = sorted(recommendations.items(), key=lambda x: x[1], reverse=True)
        return [{"item": item, "lift": round(lift, 3)} for item, lift in sorted_recs[:top_n]]
