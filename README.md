# Apriori Recommendation Engine

An end-to-end market basket analysis system: mines 300 synthetic transactions for frequent item co-purchase patterns using the Apriori algorithm, visualizes the strongest associations, and serves live "what to recommend next" predictions through a REST API — the same technique behind "customers who bought this also bought..." features in e-commerce.

## Architecture

```
data/transactions.csv  -->  apriori_engine.py  -->  run_pipeline.py (CLI + chart)
                                    |
                                    v
                                 api.py (Flask REST API)
```

- **apriori_engine.py** — core logic: loading data, encoding transactions, mining frequent itemsets, generating association rules, and a `RecommendationEngine` class that answers "given this cart, what's next?"
- **run_pipeline.py** — CLI entry point: runs the full pipeline and saves a visualization
- **visualize.py** — plots the top association rules by lift
- **api.py** — Flask REST API exposing live recommendations

## How the algorithm works

1. **Encode transactions**: Each transaction is converted into a one-hot encoded boolean row (1 if an item is present, 0 otherwise).
2. **Mine frequent itemsets**: Apriori exploits the fact that if an itemset is infrequent, every superset of it is also infrequent — so the search space is pruned aggressively instead of checking every possible item combination.
3. **Generate rules**: From frequent itemsets, rules like `{chicken} -> {rice, onion}` are scored by:
   - **Support** — how often the itemset appears across all transactions
   - **Confidence** — P(consequent | antecedent), how reliable the rule is
   - **Lift** — how much more likely the consequent is given the antecedent, versus random chance (lift > 1 means a real association, not coincidence)
4. **Recommend**: At request time, the engine finds all rules whose antecedent is a subset of the customer's current cart, and returns the highest-lift consequent items.

## Tech Stack

Python, pandas, mlxtend, Flask, matplotlib

## Run locally

Install dependencies:
```
pip install -r requirements.txt
```

Run the CLI pipeline (prints itemsets/rules, saves a chart to `output/top_rules.png`):
```
python run_pipeline.py
```

Run the API:
```
python api.py
```

Then request a recommendation:
```
curl -X POST http://127.0.0.1:5000/recommend \
  -H "Content-Type: application/json" \
  -d '{"cart": ["chicken", "rice"]}'
```

Example response:
```json
{
  "cart": ["chicken", "rice"],
  "recommendations": [
    {"item": "onion", "lift": 8.081}
  ]
}
```

## Sample Visualization

`output/top_rules.png` shows the top 10 association rules ranked by lift — at a glance, the strongest, most actionable patterns in the data.

## Roadmap

- Swap the synthetic dataset for a real-world one (e.g. Instacart, UCI Online Retail)
- Persist trained rules instead of retraining on every API startup
- Add a scheduled retraining job to keep recommendations fresh as new transaction data arrives
- Add caching for repeated cart lookups
