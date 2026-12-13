"""Рисунки для отчёта: баланс классов, матрица ошибок, примеры."""

import sys

from src.config import short_label


def _pyplot():
    """В скрипте рисуем без окна, в ноутбуке оставляем уже выбранный backend."""
    import matplotlib

    if "matplotlib.pyplot" not in sys.modules:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_class_balance(labels: list[str]):
    """Горизонтальная диаграмма: сколько фото каждого класса в выборке."""
    plt = _pyplot()
    counts: dict[str, int] = {}
    for label in labels:
        counts[label] = counts.get(label, 0) + 1
    names = [short_label(label) for label in counts]
    values = list(counts.values())

    fig, ax = plt.subplots(figsize=(10, 12))
    ax.barh(names, values, color="#2f6f4e")
    ax.invert_yaxis()
    ax.set_xlabel("Число фото")
    ax.set_title("Состав проверочной выборки")
    fig.tight_layout()
    return fig


def plot_confusion_matrix(y_true: list[str], y_pred: list[str], labels: list[str]):
    """Матрица ошибок по всем классам, которые встретились в выборке."""
    plt = _pyplot()
    from sklearn.metrics import confusion_matrix

    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(14, 12))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax, fraction=0.046)
    ticks = range(len(labels))
    short = [short_label(label) for label in labels]
    ax.set_xticks(list(ticks), short, rotation=90, fontsize=7)
    ax.set_yticks(list(ticks), short, fontsize=7)
    ax.set_xlabel("Предсказание")
    ax.set_ylabel("Истинный класс")
    ax.set_title("Матрица ошибок")
    fig.tight_layout()
    return fig


def plot_prediction_grid(items: list[dict]):
    """Сетка примеров: фото, истинный класс, предсказание и уверенность.

    У каждой карточки ключи image, true_label, pred_label, confidence.
    """
    plt = _pyplot()
    count = len(items)
    if count == 0:
        fig, ax = plt.subplots()
        ax.axis("off")
        ax.set_title("Нет примеров")
        return fig

    columns = min(3, count)
    rows = (count + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(4 * columns, 4.4 * rows))
    flat = axes.ravel() if count > 1 else [axes]

    for ax in flat:
        ax.axis("off")

    for ax, item in zip(flat, items):
        ax.imshow(item["image"])
        ax.axis("off")
        correct = item["true_label"] == item["pred_label"]
        mark = "верно" if correct else "ошибка"
        color = "#1b7f4e" if correct else "#a12626"
        ax.set_title(
            f"{mark}\nистина: {short_label(item['true_label'])}\n"
            f"модель: {short_label(item['pred_label'])}\n"
            f"{item['confidence'] * 100:.1f}%",
            fontsize=9,
            color=color,
        )

    fig.tight_layout()
    return fig
