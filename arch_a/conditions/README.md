# Conditions

SciFive-base and Flan-T5-base write the conditions from the title, keywords and abstract, then vote.

| Training data | Official score |
|---|---|
| **Competition only (final)** | **0.519** |
| + 500 external articles | 0.523 |
| + 4,920 external articles | 0.534 |

- 5-fold scores on the 416 training articles.
- Kaggle forbids external data, so the last two rows are experiments. 0.534 is the best of several votes, picked after seeing the scores.

Notebooks with outputs: [final method and comparison](conditions_kaggle.ipynb), [training with external data](external_data_kaggle.ipynb).
