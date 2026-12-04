"""Architecture / data-flow diagram for the report."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from src import config as C


def box(ax, x, y, w, h, text, fc="#e8f0fa", ec="#3b6ea5", fs=7.2, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")


def arrow(ax, x1, y1, x2, y2, color="#444", style="-|>", ls="-"):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=color, lw=1.1, ls=ls, shrinkA=0, shrinkB=0))


def main():
    fig, ax = plt.subplots(figsize=(10.2, 5.6)); ax.set_xlim(0, 20); ax.set_ylim(0, 11); ax.axis("off")
    # --- offline lane
    ax.text(0.1, 10.5, "OFFLINE  (python -m src.train)", fontsize=8, fontweight="bold", color="#3b6ea5")
    xs = [0.1, 3.7, 7.3, 10.9, 14.5]
    labels = ["transactions.csv\n(PaySim schema)", "Temporal split\ntrain d1-21 | val d22-25\n| test d26-30",
              "Preprocessor\nFIT ON TRAIN ONLY\nwinsor-impute-scale-OHE", "Baselines + HistGB\n(pos-weight, tuned\non val PR-AUC)",
              "Thresholds (on val)\nreview = top 2%\nblock = P>=80%"]
    for x, t in zip(xs, labels):
        box(ax, x, 8.2, 3.2, 1.9, t)
    for a, b in zip(xs[:-1], xs[1:]):
        arrow(ax, a + 3.2, 9.15, b, 9.15)
    box(ax, 17.9, 8.2, 2.0, 1.9, "artifacts/\n*.joblib\nmetadata.json\ndrift_reference", fc="#fff4d6", ec="#b8860b", fs=6.8)
    arrow(ax, 14.5 + 3.2, 9.15, 17.9, 9.15)

    # --- online lane
    ax.text(0.1, 7.2, "ONLINE / BATCH SERVING", fontsize=8, fontweight="bold", color="#2e7d32")
    box(ax, 0.1, 4.7, 2.6, 1.8, "Client\nJSON transaction", fc="#eaf6ea", ec="#2e7d32")
    box(ax, 3.7, 4.7, 3.4, 1.8, "Flask  /predict  /health\n/metrics\nPydantic validation\n(400 / 422 / 413)", fc="#eaf6ea", ec="#2e7d32")
    box(ax, 8.1, 4.7, 3.6, 1.8, "FraudScorer\npreprocessor.transform ->\nHistGB.predict_proba", fc="#eaf6ea", ec="#2e7d32")
    box(ax, 12.7, 4.7, 3.2, 1.8, "Decision tiers\nallow / review / block\n+ warnings, latency", fc="#eaf6ea", ec="#2e7d32")
    box(ax, 16.9, 4.7, 3.0, 1.8, "JSON response\n+ structured log line", fc="#eaf6ea", ec="#2e7d32")
    for a, b in [(2.7, 3.7), (7.1, 8.1), (11.7, 12.7), (15.9, 16.9)]:
        arrow(ax, a, 5.6, b, 5.6)
    box(ax, 0.1, 2.2, 3.4, 1.7, "Batch CLI predict_batch.py\nchunked CSV -> scored CSV\n+ rejects file", fc="#eaf6ea", ec="#2e7d32")
    arrow(ax, 3.5, 3.05, 8.6, 4.7)
    box(ax, 8.1, 2.2, 3.6, 1.7, "Heuristic fallback rule\n(model error / artifact\nmissing) - never auto-blocks", fc="#fde8e8", ec="#c62828")
    arrow(ax, 9.9, 4.7, 9.9, 3.9, color="#c62828", ls="--")
    arrow(ax, 11.7, 3.05, 13.2, 4.7, color="#c62828", ls="--")
    arrow(ax, 18.3, 8.2, 10.6, 6.5, color="#b8860b")
    ax.text(14.6, 7.5, "load at start-up", fontsize=6.8, color="#b8860b", rotation=-12)

    # --- monitoring lane
    ax.text(0.1, 1.5, "MONITORING", fontsize=8, fontweight="bold", color="#6a1b9a")
    box(ax, 12.7, 0.1, 3.2, 1.6, "Daily drift job\nPSI + KS vs train ref\nscore & missing-rate", fc="#f3e8fa", ec="#6a1b9a")
    box(ax, 16.9, 0.1, 3.0, 1.6, "Alerts / retrain\nwarn 0.10  alert 0.25\np99, errors, fallback", fc="#f3e8fa", ec="#6a1b9a")
    arrow(ax, 18.4, 4.7, 14.3, 1.7, color="#6a1b9a", ls="--")
    arrow(ax, 15.9, 0.9, 16.9, 0.9, color="#6a1b9a")
    fig.tight_layout(); fig.savefig(C.FIG_DIR / "architecture.png", dpi=170); plt.close(fig)


if __name__ == "__main__":
    main()
