"""Два компактных графика для итогового отчёта команды.

Запуск из корня проекта после загрузки официальных CSV в data/raw:
    python src/render_final_report_figures.py
"""

import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

metrics = json.loads((ROOT / "results/final/latest_fold0_evaluation.json").read_text())
labels = ["Сергей 18", "Сергей 50", "Пара Сергея", "+ Антон", "Антон 18"]
keys = ["sergey_resnet18", "sergey_resnet50", "sergey_pair",
        "sergey_plus_anton", "anton_resnet18"]
values = [metrics[key]["balanced_accuracy"] for key in keys]
colors = ["#7ba7c7", "#527ea4", "#1c5f8c", "#b79069", "#b6b6b6"]

fig, ax = plt.subplots(figsize=(9, 3.2), layout="constrained")
bars = ax.barh(labels[::-1], values[::-1], color=colors[::-1], height=0.65)
ax.set_xlim(0, 0.8)
ax.set_xlabel("Balanced Accuracy на fold 0")
ax.set_title("Сравнимые модели и ансамбли · 1144 кропа")
ax.grid(axis="x", alpha=0.2)
ax.set_axisbelow(True)
for bar, value in zip(bars, values[::-1]):
    ax.text(value + 0.008, bar.get_y() + bar.get_height() / 2,
            f"{value:.3f}", va="center", fontsize=9)
fig.savefig(OUT / "final_fold0_ba.png", dpi=180)
plt.close(fig)

with (ROOT / "data/raw/train.csv").open(encoding="utf-8-sig", newline="") as handle:
    counts = Counter(int(row["Target"]) for row in csv.DictReader(handle))
target_ids = list(range(30))

fig, ax = plt.subplots(figsize=(9, 3.0), layout="constrained")
ax.bar(target_ids, [counts[i] for i in target_ids], color="#6e9a80", width=0.78)
ax.set_xticks(target_ids[::2])
ax.set_xlabel("Индекс класса")
ax.set_ylabel("Число исходных train-кропов")
ax.set_title("Неравномерность классов в официальном обучающем наборе")
ax.grid(axis="y", alpha=0.2)
ax.set_axisbelow(True)
fig.savefig(OUT / "train_class_distribution.png", dpi=180)
plt.close(fig)

print("Сохранено:", OUT / "final_fold0_ba.png", "и", OUT / "train_class_distribution.png")
