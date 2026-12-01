"""Group model assignment, v1: k-means taste personas (clustering family).

One script that reproduces every number for the slides:
  1. loads the data and prints a data dictionary,
  2. splits respondents 70/30 at random (train / test),
  3. draws the training elbow and the test elbow from the trained centers,
  4. fits v1 (k-means personas) and the baseline (one group = community average),
  5. compares them on the test people,
  6. runs the decision rule on a new quiz answer,
  7. puts a value on the difference, with the assumptions printed.

    python model_v1.py                    # synthetic data in data/synthetic
    python model_v1.py --data data/real   # same steps on the real form export

Charts are written to reports/v1/.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.cluster import KMeans  # noqa: E402

from smell.data import Responses, load_catalog, node_table, parse_form  # noqa: E402
from smell.evaluate import split, user_metrics  # noqa: E402
from smell.models import PersonaCluster, Popularity, TasteProfile  # noqa: E402

TEST_FRAC = 0.30
SEED = 0
K_RANGE = range(1, 9)
SHRINK = 5    # pseudo-ratings pulling a persona's average toward the community average
TOP_N = 3     # decision rule: show each new user this many products

# Value assumptions. These are MADE UP for illustration; replace them with real figures.
ASSUME = {
    "new quiz users per month": 5_000,
    "products shown per user": TOP_N,
    "chance a shown product the user likes leads to a purchase": 0.05,
    "chance a shown product the user does not like leads to a purchase": 0.005,
    "affiliate commission per purchase ($)": 8.00,
}

# A realistic new user: answers on the survey's 1-6 scale (1 = strongly dislike, 6 = strongly like).
NEW_USER = {
    "Fresh roses": 2, "Christmas tree (Evergreen)": 5, "Air outside after summer rain": 6,
    "Freshly baked cinnamon rolls": 3, "Vanilla candle": 2, "Freshly sliced ginger": 4,
    "Fresh peaches": 3, "Clean laundry": 6, "Orange peel": 5,
}


def find_elbow(ks, values):
    """k where the curve bends most: the point farthest below the straight line joining
    its two ends, after scaling both axes to 0-1."""
    x = (np.array(ks) - ks[0]) / (ks[-1] - ks[0])
    y = np.array(values)
    y = (y - y.min()) / (y.max() - y.min())
    chord = y[0] + (y[-1] - y[0]) * x
    return list(ks)[int(np.argmax(chord - y))]


def elbow_curves(train_profiles, test_profiles):
    """Average squared distance from each person to their persona center, for k = 1..8.
    Centers are fit on training people only; test people are assigned to those centers."""
    rows = []
    for k in K_RANGE:
        km = KMeans(k, n_init=10, random_state=SEED).fit(train_profiles)
        d_test = km.transform(test_profiles).min(axis=1) ** 2
        rows.append({"k": k, "train": km.inertia_ / len(train_profiles), "test": d_test.mean()})
    return pd.DataFrame(rows).set_index("k")


def recommend(model, catalog, answers, n=TOP_N):
    """Decision rule: from one new user's quiz answers, assign a persona and return the
    n survey products with the highest predicted rating for that persona."""
    quiz_cols = model.profile.item_mean.index
    raw = pd.DataFrame([answers])[list(quiz_cols)]
    quiz = (raw - 3.5) * 0.8  # same 1-6 scale conversion as the form loader
    quiz.index = pd.Index(["new user"], name="respondent")
    resp = Responses(quiz, pd.DataFrame(columns=["respondent", "product_id", "rating"]),
                     pd.Series([[]], index=quiz.index))
    persona = int(model.assign(resp)[0])
    pred = model.predict(resp).iloc[0]
    surveyed = catalog.index[catalog["in_survey"].astype(bool)]
    top = pred[surveyed].nlargest(n)
    return persona, pd.DataFrame({"product": catalog.loc[top.index, "name"],
                                  "category": catalog.loc[top.index, "category"],
                                  "predicted rating (1-5)": top.round(2)})


def monthly_value(liked_share):
    a = ASSUME
    shown = a["new quiz users per month"] * a["products shown per user"]
    liked = shown * liked_share
    buys = (liked * a["chance a shown product the user likes leads to a purchase"]
            + (shown - liked) * a["chance a shown product the user does not like leads to a purchase"])
    return {"products shown": shown, "liked products shown": liked,
            "purchases": buys, "commission ($)": buys * a["affiliate commission per purchase ($)"]}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", type=Path, default=Path("data/synthetic"))
    ap.add_argument("--out", type=Path, default=Path("reports/v1"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    # 1. Data
    catalog = load_catalog(args.data / "catalog.csv")
    nodes = node_table(catalog)
    form = pd.read_csv(args.data / "form_responses.csv")
    resp = parse_form(form, catalog)
    print("=== 1. Data ===")
    print(f"source: {args.data} ({'SYNTHETIC: simulated by smell/simulate.py' if 'synthetic' in str(args.data) else 'real form export'})")
    print(f"one row per survey respondent: {len(resp.quiz)} respondents")
    print(f"period: {form['Timestamp'].min()} to {form['Timestamp'].max()}")
    print(f"product ratings (answer key, used only to evaluate): {len(resp.ratings)} on "
          f"{resp.ratings.product_id.nunique()} survey products; catalog of {len(catalog)} products")
    print("data dictionary (clustering has no outcome column):")
    for q in resp.quiz.columns:
        print(f"  feature  '{q}': 1-6 scale, rescaled to -2..+2, then mapped to 10 scent nodes")
    print("  answer key  'Rate the products you have smelled [product]': 1-5, blank if not smelled (evaluation only)")
    print("  optional  'Scented products you already love': free text (not used by v1)")

    # 2. Split
    train, test = split(resp, TEST_FRAC, SEED)
    print("\n=== 2. Split ===")
    print(f"random 70/30 split of respondents (seed {SEED}): {len(train.quiz)} train / {len(test.quiz)} test")

    # 3. Elbow, train and test
    profile = TasteProfile().fit(train.quiz)
    u_train = profile.transform(train, nodes).to_numpy()
    u_test = profile.transform(test, nodes).to_numpy()
    curves = elbow_curves(u_train, u_test)
    k_train, k_test = find_elbow(curves.index, curves.train), find_elbow(curves.index, curves.test)
    print("\n=== 3. Elbow (average squared distance to persona center) ===")
    print(curves.round(3).to_string())
    print(f"elbow on train at k = {k_train}; elbow on test (trained centers) at k = {k_test}; "
          f"{'SAME k' if k_train == k_test else 'DIFFERENT k'}")
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True)
    for a, col, k in [(ax[0], "train", k_train), (ax[1], "test", k_test)]:
        a.plot(curves.index, curves[col], "o-", color="#333")
        a.plot(k, curves.loc[k, col], "o", ms=12, mfc="none", mec="#c0392b", mew=2)
        a.set_title(f"{col.capitalize()} ({len(train.quiz) if col == 'train' else len(test.quiz)} people), elbow at k = {k}")
        a.set_xlabel("number of personas (k)")
    ax[0].set_ylabel("avg squared distance to center")
    fig.tight_layout()
    fig.savefig(args.out / "elbow_train_test.png", dpi=200)

    # 4. Fit baseline (one group) and v1 (k personas)
    k = k_train
    base = Popularity().fit(train, nodes)
    v1 = PersonaCluster(k=k, shrink=SHRINK, seed=SEED).fit(train, nodes)
    print(f"\n=== 4. v1 fit: k-means, k = {k} personas ===")
    centers = pd.DataFrame(v1.kmeans.cluster_centers_, columns=nodes.columns)
    sizes = np.bincount(v1.kmeans.labels_, minlength=k)
    surveyed = train.ratings.product_id.unique()
    for c in range(k):
        likes = ", ".join(centers.loc[c].nlargest(2).index)
        dislikes = ", ".join(centers.loc[c].nsmallest(2).index)
        top = (v1.pop.mean + v1.deviation.loc[c])[surveyed].nlargest(3).index
        print(f"  persona {c}: {sizes[c]} people; likes {likes}; dislikes {dislikes}; "
              f"top products: {'; '.join(catalog.loc[top, 'name'])}")
    print(f"training inertia (avg squared distance to center): {curves.loc[k, 'train']:.3f} "
          f"vs {curves.loc[1, 'train']:.3f} with one group")

    # 5. Test: baseline vs v1
    m = {"Baseline (one group)": user_metrics(base.predict(test), test),
         f"v1 (k = {k} personas)": user_metrics(v1.predict(test), test)}
    table = pd.DataFrame({name: {"avg rating miss (pts, 1-5)": pu.mae.mean(),
                                 "top pick liked": pu["liked@1"].mean(),
                                 "top 3 liked": pu["liked@3"].mean()} for name, pu in m.items()}).T
    print(f"\n=== 5. Test people ({len(test.quiz)}): baseline vs v1 ===")
    print("'liked' = rated 4 or 5; top picks ranked among products each person rated")
    print(table.round(3).to_string())
    fig, ax = plt.subplots(figsize=(5, 3.5))
    vals = table["top 3 liked"] * 100
    bars = ax.bar(["Baseline\n(one group)", f"v1\n({k} personas)"], vals, color=["#999", "#333"])
    ax.bar_label(bars, fmt="%.0f%%")
    ax.set_ylabel("% of top-3 picks the person liked")
    ax.set_ylim(0, 100)
    ax.set_title(f"Test people (n = {len(test.quiz)})")
    fig.tight_layout()
    fig.savefig(args.out / "test_baseline_vs_v1.png", dpi=200)

    # 6. Decision on a new input
    persona, picks = recommend(v1, catalog, NEW_USER)
    print("\n=== 6. Decision rule: show the top 3 survey products for the user's persona ===")
    print("new user's answers (1-6):", NEW_USER)
    print(f"assigned persona {persona}; recommended:")
    print(picks.to_string())

    # 7. Value
    print("\n=== 7. Value per month, baseline vs v1 (ASSUMPTIONS ARE MADE UP) ===")
    for key, val in ASSUME.items():
        print(f"  assumption: {key} = {val}")
    value = pd.DataFrame({name: monthly_value(table.loc[name, "top 3 liked"]) for name in table.index}).T
    value.loc["v1 minus baseline"] = value.iloc[1] - value.iloc[0]
    print(value.round(1).to_string())

    print(f"\ncharts written to {args.out}/")


if __name__ == "__main__":
    main()
