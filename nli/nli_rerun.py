"""NLI check of Multilingual-E5-Large on Arabic (section "Model Selection").

Usage (from the repository root):  python nli/nli_rerun.py
Writes nli/nli_pairs_e5.csv (score of every pair) and nli/nli_stats_e5.json.
Needs internet access the first time, to download the dataset and the model.

Mirrors the notebook: Arabic-NLi-Pair-Class train split, random.seed(786),
1000 random rows, 'query: ' prefix, E5 embeddings (model normalises, so dot = cosine).
Reports stats on the RAW cosine scale (and the normalised scale for comparison).
"""
import random, json, sys, os
import numpy as np, pandas as pd
from scipy import stats
from huggingface_hub import hf_hub_download
from sentence_transformers import SentenceTransformer

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
path = hf_hub_download("Omartificial-Intelligence-Space/Arabic-NLi-Pair-Class", "train.csv", repo_type="dataset")
NLi_df = pd.read_csv(path)
print("dataset rows:", len(NLi_df), "| columns:", list(NLi_df.columns))

model = SentenceTransformer("intfloat/multilingual-e5-large")
LO, HI = 0.7, 1.0
norm = lambda s: (np.clip(s, LO, HI) - LO) / (HI - LO)

# ---- 1. pair sample, exactly as cells 43, 45, 49-51 ----
random.seed(786)
idx = random.sample(range(len(NLi_df)), 1000)
P = ["query: " + NLi_df.premise.iloc[i] for i in idx]
H = ["query: " + NLi_df.hypothesis.iloc[i] for i in idx]
L = np.array([NLi_df.label.iloc[i] for i in idx])
pe = model.encode(P, convert_to_numpy=True, batch_size=32).astype(np.float64)
he = model.encode(H, convert_to_numpy=True, batch_size=32).astype(np.float64)
raw = np.einsum("ij,ij->i", pe, he)
pd.DataFrame({"row": idx, "label": L, "raw": raw, "norm": norm(raw)}).to_csv(OUT + "/nli_pairs_e5.csv", index=False)

names = {0: "Entailment", 1: "Neutral", 2: "Contradiction"}
res = {}
def block(scale, s):
    g = {k: s[L == k] for k in (0, 1, 2)}
    print(f"\n=========== {scale} scale ===========")
    print(pd.DataFrame([[names[k], len(v), v.mean(), np.median(v), v.std(ddof=1), v.min(), v.max()] for k, v in g.items()],
                       columns=["Category", "n", "Mean", "Median", "SD", "Min", "Max"]).round(4).to_string(index=False))
    for k, v in g.items():
        print(f"Shapiro {names[k]}: p = {stats.shapiro(v).pvalue:.6f}")
    print(f"Levene: p = {stats.levene(*g.values()).pvalue:.4f}")
    F = stats.f_oneway(*g.values()); KW = stats.kruskal(*g.values())
    print(f"ANOVA F = {F.statistic:.2f}, p = {F.pvalue:.2e} | Kruskal-Wallis H = {KW.statistic:.2f}, p = {KW.pvalue:.2e}")
    out = {}
    for a, b in [(0, 1), (0, 2), (1, 2)]:
        x, y = g[a], g[b]
        mw = stats.mannwhitneyu(x, y, alternative="two-sided")
        sp = np.sqrt(((len(x)-1)*x.var(ddof=1) + (len(y)-1)*y.var(ddof=1)) / (len(x)+len(y)-2))
        d = (x.mean() - y.mean()) / sp
        rb = 2 * mw.statistic / (len(x) * len(y)) - 1
        print(f"{names[a]} vs {names[b]}: U = {mw.statistic:.1f}, p = {mw.pvalue:.2e} (Bonferroni x3 = {min(1, 3*mw.pvalue):.2e}), Cohen's d = {d:.3f}, rank-biserial r = {rb:.3f}")
        out[f"{a}-{b}"] = dict(U=float(mw.statistic), p=float(mw.pvalue), d=float(d), r_rb=float(rb))
    res[scale] = out
block("RAW cosine", raw)
block("NORMALISED (clipped at 0.7)", norm(raw))

above = raw > LO
n_above = int(above.sum())
print(f"\n=========== threshold 0.7 (raw) ===========")
print(f"pairs above 0.7: {n_above} of 1000")
for k in (0, 1, 2):
    print(f"  {names[k]}: {int((above & (L == k)).sum())} ({100*(above & (L == k)).sum()/max(n_above,1):.1f}% of pairs above 0.7)")
for k in (0, 1, 2):
    print(f"  share of {names[k]} pairs that are above 0.7: {100*(above & (L == k)).sum()/(L == k).sum():.1f}%")
for t in (0.75, 0.8, 0.85, 0.9):
    a = raw > t
    print(f"  above {t}: {int(a.sum())} pairs, {100*(a & (L == 0)).sum()/max(a.sum(),1):.1f}% entailment")

# ---- 2. triplet ordering (cells 16-25, 35-43): 1000 random perfect triplets ----
grouped = [g.reset_index(drop=True) for _, g in NLi_df.sort_values("label").groupby("premise")]
perfect = [g for g in grouped if len(g) == 3 and set(g.label) == {0, 1, 2}]
random.seed(786)
samp = random.sample(perfect, 1000)
prem = model.encode([g.premise.iloc[0] for g in samp], convert_to_numpy=True, batch_size=32)
hyp = model.encode([h for g in samp for h in g.hypothesis], convert_to_numpy=True, batch_size=32).reshape(1000, 3, -1)
labs = np.array([list(g.label) for g in samp])
sims = np.einsum("nd,nkd->nk", prem, hyp)
print(f"\n=========== triplets (n = 1000 of {len(perfect)} complete triplets, no 'query:' prefix as in calc_one_triplet) ===========")
for scale, S in [("raw", sims), ("clipped/normalised", norm(sims))]:
    sc = np.array([[S[i][list(labs[i]).index(k)] for k in (0, 1, 2)] for i in range(1000)])
    full = np.mean((sc[:, 0] > sc[:, 1]) & (sc[:, 1] > sc[:, 2]))
    ec = np.mean(sc[:, 0] > sc[:, 2]); en = np.mean(sc[:, 0] > sc[:, 1]); nc = np.mean(sc[:, 1] > sc[:, 2])
    ties = np.mean((sc[:, 0] == sc[:, 2]))
    print(f"{scale}: E>N>C {100*full:.1f}% | E>C {100*ec:.1f}% | E>N {100*en:.1f}% | N>C {100*nc:.1f}% | E=C ties {100*ties:.1f}%")
json.dump(res, open(OUT + "/nli_stats_e5.json", "w"), indent=1)
