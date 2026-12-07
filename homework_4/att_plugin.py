"""HW4 Problem 2(c),(d): plug-in ATT estimate on the LaLonde data and a bootstrap 95% CI.

Usage:  python att_plugin.py [n_bootstrap]     (default 200; about 45 minutes on 2 cores)
"""
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, GroupKFold

SEED = 42
URL = "https://raw.githubusercontent.com/anishazaveri/austen_plots/master/data/imbens-raw/"
COLS = ["treatment", "age", "education", "black", "hispanic", "married", "nodegree", "RE74", "RE75", "RE78"]


def load_lalonde():
    """Same data and formatting as the course ATT tutorial notebook."""
    read = lambda f: pd.read_csv(URL + f, header=None, sep=r"\s\s", names=COLS, engine="python")
    df = pd.concat([read("psid_controls.txt"), read("nswre74_treated.txt")]).reset_index(drop=True)
    df = df.drop(columns="nodegree")
    df["pos74"] = (df.RE74 > 0).astype(int)
    df["pos75"] = (df.RE75 > 0).astype(int)
    df["treatment"] = df.treatment.astype(int)
    return df.drop(columns=["RE78", "treatment"]), df.RE78, df.treatment


def plugin_att(X, Y, A, splits):
    """Cross-fit Q(a, x) with the tutorial's random forest, then average Q(1,x) - Q(0,x) over the treated."""
    Xa = X.copy()
    Xa["A"] = A.values
    Q0, Q1 = np.zeros(len(Y)), np.zeros(len(Y))
    for train, test in splits:
        q = RandomForestRegressor(random_state=SEED, n_estimators=500, n_jobs=-1)
        q.fit(Xa.iloc[train], Y.iloc[train])
        x0, x1 = Xa.iloc[test].copy(), Xa.iloc[test].copy()
        x0["A"], x1["A"] = 0, 1
        Q0[test], Q1[test] = q.predict(x0), q.predict(x1)
    treated = A.values == 1
    return (Q1 - Q0)[treated].mean()


def main():
    B = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    X, Y, A = load_lalonde()
    n = len(Y)

    # (c) point estimate: 10-fold cross-fitting, as in the tutorial
    est = plugin_att(X, Y, A, list(KFold(10, shuffle=True, random_state=SEED).split(X)))
    print(f"Plug-in ATT estimate: {est:.1f}")

    # (d) bootstrap: resample rows, redo the whole procedure.
    # Folds are grouped by original row so duplicated rows never sit in both train and test.
    rng = np.random.default_rng(SEED)
    boot = []
    for b in range(B):
        i = rng.integers(0, n, n)
        splits = list(GroupKFold(10).split(i, groups=i))
        boot.append(plugin_att(X.iloc[i], Y.iloc[i], A.iloc[i], splits))
        print(f"bootstrap {b + 1}/{B}", flush=True)
    if B > 1:
        lo, hi = np.percentile(boot, [2.5, 97.5])
        print(f"95% bootstrap CI: [{lo:.1f}, {hi:.1f}]   (SE {np.std(boot, ddof=1):.1f}, B={B})")


if __name__ == "__main__":
    main()
