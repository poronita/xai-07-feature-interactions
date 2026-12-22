# Finding interactions with Friedman's H

**Question:** Can the H statistic find an interaction that was planted on purpose?

## Result

![result](figure.png)

| pair | H |
|---|---|
| x0 & x1 | 0.9336 |
| x0 & x4 | 0.1293 |
| x1 & x4 | 0.1101 |
| x0 & x3 | 0.0943 |
| x1 & x3 | 0.0872 |
| x2 & x3 | 0.0812 |
| x1 & x2 | 0.0459 |
| x2 & x4 | 0.0429 |
| x0 & x2 | 0.0381 |
| x3 & x4 | 0.0369 |

H picks out the planted pair: 0.93 for x0 and x1, at most 0.13 for every other pair.

## Run it

```bash
pip install -r requirements.txt
python -m unittest -v
python experiment.py
```

`notebook.ipynb` is the same thing as a self-contained Kaggle notebook. No downloads needed.

## Keep in mind

Synthetic data with a known answer. H is noisy when the main effects are weak.

This is a small teaching study. The numbers describe this setup only, and an explanation of a
model is not evidence that a feature causes anything.
