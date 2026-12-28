"""Draws Figures 7.1-7.3 (media/Picture 7.1-7.3.png) from nli/nli_pairs_e5.csv.

Usage (from the repository root):  python nli/redraw_nli_figures.py
"""
import os, sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
HERE = os.path.dirname(os.path.abspath(__file__))
d = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "nli_pairs_e5.csv"))
out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "..", "media")
scores = d["norm"].to_numpy(); labels = d["label"].to_numpy()
XL = "Normalised Cosine Similarity Score"
# Picture 7.1: KDE heatmap (cell 56, second figure)
plt.figure(figsize=(8, 6))
X, Y = np.meshgrid(np.linspace(scores.min(), scores.max(), 100), np.linspace(-0.5, 2.5, 100))
Z = np.reshape(gaussian_kde(np.vstack([scores, labels]))(np.vstack([X.ravel(), Y.ravel()])).T, X.shape)
im = plt.contourf(X, Y, Z, levels=20, cmap="YlOrRd")
plt.scatter(scores, labels, alpha=0.3, s=1, color="black")
plt.xlabel(XL); plt.ylabel("NLI Label")
plt.title("KDE Density Heatmap: NLI Labels vs Normalised Cosine Similarity")
plt.yticks([0, 1, 2], ["Entailment (0)", "Neutral (1)", "Contradiction (2)"])
plt.colorbar(im).set_label("Density"); plt.tight_layout(); plt.savefig(f"{out}/Picture 7.1.png", dpi=100); plt.close()
# Pictures 7.2 / 7.3: histograms (cell 58)
cats, cols = ["Entailment", "Neutral", "Contradiction"], ["blue", "orange", "red"]
for fname, keep, title in [("Picture 7.2.png", (0, 1, 2), "Distribution Comparison: Entailment vs Neutral vs Contradiction"),
                           ("Picture 7.3.png", (0, 2), "Distribution Comparison: Entailment vs Contradiction")]:
    plt.figure(figsize=(8, 6))
    for i in keep:
        plt.hist(scores[labels == i], alpha=0.6, label=cats[i], color=cols[i], bins=30, density=True)
    plt.xlabel(XL); plt.ylabel("Density"); plt.title(title); plt.legend(); plt.tight_layout()
    plt.savefig(f"{out}/{fname}", dpi=100); plt.close()
print("done")
