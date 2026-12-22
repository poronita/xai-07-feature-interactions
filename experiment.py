"""Friedman's H statistic on data where only x0*x1 interact."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor

SEED = 13


def make_data(n=1500, seed=SEED):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, size=(n, 5))
    y = 2 * X[:, 0] * X[:, 1] + X[:, 2] + 0.5 * X[:, 3] + rng.normal(0, 0.1, n)
    return X, y


def pd_at(f, X, cols):
    """Centred partial dependence evaluated at the rows of X itself."""
    out = np.empty(len(X))
    for i, row in enumerate(X):
        Z = X.copy()
        Z[:, cols] = row[cols]
        out[i] = f(Z).mean()
    return out - out.mean()


def h_statistic(f, X, j, k):
    both = pd_at(f, X, [j, k])
    rest = both - pd_at(f, X, [j]) - pd_at(f, X, [k])
    return float(np.sqrt(np.sum(rest ** 2) / np.sum(both ** 2)))


def run():
    X, y = make_data()
    model = GradientBoostingRegressor(random_state=SEED).fit(X, y)
    sample = X[:150]  # H is quadratic in rows, keep it small
    pairs = [(j, k) for j in range(5) for k in range(j + 1, 5)]
    table = pd.DataFrame({"pair": [f"x{j} & x{k}" for j, k in pairs],
                          "H": [h_statistic(model.predict, sample, j, k) for j, k in pairs]})
    table = table.sort_values("H", ascending=False)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(table.pair, table.H, color=["#d9531e" if p == "x0 & x1" else "#a9a49a" for p in table.pair])
    ax.invert_yaxis()
    ax.set_xlabel("H (share of joint effect that is interaction)")
    return table, fig


if __name__ == "__main__":
    from report import save

    save(*run())
