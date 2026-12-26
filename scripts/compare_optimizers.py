from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# Konfigurasi lokasi file
PROJECT_ROOT = Path(__file__).resolve().parent.parent

METRICS_PATH = (
    PROJECT_ROOT / "results" / "metrics" / "revised_results.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "results" / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Membaca hasil eksperimen
df = pd.read_csv(METRICS_PATH)

optimizers = df["optimizer"]

metrics = {
    "test_accuracy": "Akurasi",
    "weighted_precision": "Precision",
    "weighted_recall": "Recall",
    "weighted_f1_score": "F1-Score"
}

colors = [
    "#594331",
    "#947044",
    "#C3A574",
    "#66866B"
]


# Membuat grafik perbandingan
x = np.arange(len(optimizers))
width = 0.19

fig, ax = plt.subplots(figsize=(12, 7))

fig.patch.set_facecolor("#FAF7F0")
ax.set_facecolor("#FAF7F0")

for i, (column, label) in enumerate(metrics.items()):

    values = df[column] * 100

    bars = ax.bar(
        x + (i - 1.5) * width,
        values,
        width,
        label=label,
        color=colors[i]
    )

    ax.bar_label(
        bars,
        fmt="%.2f%%",
        padding=4,
        fontsize=9
    )


# Pengaturan tampilan
ax.set_title(
    "Perbandingan Performa Optimizer MobileNetV2",
    fontsize=17,
    fontweight="bold",
    pad=20
)

ax.set_xlabel("Optimizer", fontsize=12)
ax.set_ylabel("Nilai Metrik (%)", fontsize=12)

ax.set_xticks(x)
ax.set_xticklabels(optimizers)

ax.set_ylim(0, 100)

ax.legend(
    loc="upper center",
    ncol=4,
    frameon=False
)

ax.grid(
    axis="y",
    linestyle="--",
    alpha=0.25
)

ax.set_axisbelow(True)

ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

fig.text(
    0.5,
    0.02,
    "500 gambar | 20 kelas | 10 epoch | "
    "Learning rate 0.0001",
    ha="center",
    fontsize=10,
    color="#594331"
)

plt.tight_layout(rect=[0, 0.06, 1, 1])


# Menyimpan grafik
output_path = OUTPUT_DIR / "optimizer_comparison.png"

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight",
    facecolor=fig.get_facecolor()
)

print(f"Grafik berhasil disimpan: {output_path}")

plt.show()