"""Графики итоговой проверки из сохранённых вероятностей fold 0."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PROBS = ROOT / "results/final/probabilities"
OUT = ROOT / "docs/figures"
OUT.mkdir(parents=True, exist_ok=True)


def load(name: str) -> dict[str, np.ndarray]:
    with np.load(PROBS / f"{name}_validation.npz") as data:
        return {key: data[key] for key in data.files}


r50, r18 = load("resnet50"), load("resnet18")
assert np.array_equal(r50["ids"], r18["ids"])
y = r50["truth"]
assert np.array_equal(y, r18["target"])
blend = (r50["prob"] + r18["prob"]) / 2
guess50 = r50["prob"].argmax(1)
guess = blend.argmax(1)

with (ROOT / "data/raw/classes.csv").open(encoding="utf-8-sig", newline="") as handle:
    rows = sorted(csv.DictReader(handle), key=lambda row: int(row["Target"]))
names = [row["label_ru"] for row in rows]
report = json.loads((ROOT / "results/final/ensemble_report.json").read_text())

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

# Четыре заранее выбранных рецепта на одной и той же проверочной части.
labels = ["Наши две", "+ Антон", "+ Вика", "Все четыре"]
scores = [report["scores"][key]["balanced_accuracy"] for key in
          ("sergey", "sergey_anton", "sergey_vika", "all_team")]
fig, ax = plt.subplots(figsize=(7, 3.8))
bars = ax.barh(labels[::-1], scores[::-1], color=["#9ca3af", "#9ca3af", "#9ca3af", "#247a57"])
ax.set(xlim=(0.60, 0.69), xlabel="Balanced Accuracy на fold 0", title="Сравнение составов ансамбля")
ax.grid(axis="x", alpha=.2)
for bar, value in zip(bars, scores[::-1]):
    ax.text(value + .001, bar.get_y() + bar.get_height() / 2, f"{value:.4f}", va="center")
fig.tight_layout()
fig.savefig(OUT / "ensemble_scores.png", dpi=160)
plt.close(fig)

# Видно, каким видам растений усреднение помогло, а каким помешало.
recall50 = np.array([(guess50[y == c] == c).mean() for c in range(30)])
recall = np.array([(guess[y == c] == c).mean() for c in range(30)])
delta = recall - recall50
fig, ax = plt.subplots(figsize=(9, 7))
order = np.argsort(delta)
ax.barh([names[i] for i in order], delta[order],
        color=["#247a57" if delta[i] >= 0 else "#b54848" for i in order])
ax.axvline(0, color="#333", lw=.8)
ax.set(xlabel="Изменение полноты класса", title="Ансамбль против ResNet-50")
ax.grid(axis="x", alpha=.2)
fig.tight_layout()
fig.savefig(OUT / "class_recall_change.png", dpi=160)
plt.close(fig)

# Строка — настоящий класс, столбец — ответ модели.
matrix = np.zeros((30, 30), dtype=int)
for true, pred in zip(y, guess):
    matrix[true, pred] += 1
fig, ax = plt.subplots(figsize=(9, 8))
im = ax.imshow(matrix, cmap="Blues")
ax.set(xlabel="Предсказано", ylabel="На самом деле", title="Матрица ошибок итогового ансамбля")
ax.set_xticks(range(30)); ax.set_yticks(range(30))
ax.set_xticklabels(range(30), fontsize=7); ax.set_yticklabels(range(30), fontsize=7)
fig.colorbar(im, ax=ax, shrink=.8, label="Число кропов")
fig.tight_layout()
fig.savefig(OUT / "confusion_matrix.png", dpi=160)
plt.close(fig)
print("Готово:", *(str(path) for path in sorted(OUT.glob("*.png"))), sep="\n")
