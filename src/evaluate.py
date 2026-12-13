"""Прогон выборки через готовую модель и сохранение метрик."""

import argparse
import json
import random
from collections import defaultdict

from sklearn.metrics import accuracy_score, classification_report, f1_score

from src.config import (
    ALERT_THRESHOLD,
    DATASET_ID,
    DATASET_REVISION,
    DEFAULT_BATCH_SIZE,
    DEFAULT_PER_CLASS,
    DEFAULT_SEED,
    EXAMPLES_DIR,
    FULL_DATASET_ID,
    MODEL_ID,
    PROJECT_ROOT,
    REPORTS_DIR,
    parse_label,
)
from src.model import class_names, get_classifier
from src.predict import open_rgb
from src.visualize import plot_class_balance, plot_confusion_matrix, plot_prediction_grid


def load_rows(dataset_id: str, split: str) -> list[dict]:
    """Загружает фото и текстовые метки.

    У компактного датасета train/test лежит в колонке ``split``.
    У полного PlantVillage это отдельные срезы Hugging Face.
    """
    from datasets import load_dataset

    if dataset_id == DATASET_ID:
        table = load_dataset(dataset_id, revision=DATASET_REVISION, split="train")
        rows = []
        for row in table:
            if split != "all" and row["split"] != split:
                continue
            rows.append({"image": row["image"], "label": row["class_label"]})
        return rows

    if dataset_id == FULL_DATASET_ID:
        # У полного набора train и test — отдельные срезы, не колонка.
        hf_splits = ["train", "test"] if split == "all" else [split]
        rows = []
        for hf_split in hf_splits:
            table = load_dataset(dataset_id, "color", split=hf_split)
            names = table.features["label"].names
            rows.extend(
                {"image": row["image"], "label": names[row["label"]]}
                for row in table
            )
        return rows

    raise ValueError(
        f"Неизвестный датасет {dataset_id}. "
        f"Ожидается {DATASET_ID} или {FULL_DATASET_ID}."
    )


def stratified_sample(rows: list[dict], per_class: int, seed: int) -> list[dict]:
    """Берёт не больше ``per_class`` фото каждого класса.

    ``per_class <= 0`` оставляет все строки. Порядок внутри класса
    фиксируется seed, чтобы отчёт можно было повторить.
    """
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row["label"]].append(row)

    rng = random.Random(seed)
    sampled = []
    for label in sorted(grouped):
        bucket = list(grouped[label])
        rng.shuffle(bucket)
        if per_class > 0:
            bucket = bucket[:per_class]
        sampled.extend(bucket)
    return sampled


def _predict_batch(images, classifier, batch_size: int) -> list[dict]:
    """Возвращает лучший класс и уверенность для каждой картинки."""
    predictions = []
    for start in range(0, len(images), batch_size):
        chunk = images[start : start + batch_size]
        raw = classifier(chunk)
        if raw and isinstance(raw[0], dict):
            raw = [raw]
        for scores in raw:
            best = scores[0]
            predictions.append(
                {"label": best["label"], "confidence": float(best["score"])}
            )
        done = min(start + batch_size, len(images))
        # Четыре отметки, а не строка на каждый батч: так ноутбук не забивается логом.
        crossed = (done * 4 // len(images)) != (start * 4 // len(images))
        if crossed or done == len(images):
            print(f"  обработано {done}/{len(images)}")
    return predictions


def select_examples(records: list[dict], limit: int = 6) -> list[dict]:
    """До трёх ошибок и остальные места — верные предсказания разных культур."""
    wrong = [row for row in records if row["true_label"] != row["pred_label"]]
    right = [row for row in records if row["true_label"] == row["pred_label"]]
    chosen: list[dict] = []
    seen: set[int] = set()

    def add(row: dict) -> bool:
        chosen.append(row)
        seen.add(id(row))
        return len(chosen) >= limit

    def crops_of(rows: list[dict]) -> set[str]:
        return {parse_label(row["true_label"])[0] for row in rows}

    for row in wrong:
        if sum(item["true_label"] != item["pred_label"] for item in chosen) >= 3:
            break
        if parse_label(row["true_label"])[0] in crops_of(chosen):
            continue
        if add(row):
            return chosen

    for row in wrong:
        if sum(item["true_label"] != item["pred_label"] for item in chosen) >= 3:
            break
        if id(row) in seen:
            continue
        if add(row):
            return chosen

    for row in right:
        if len(chosen) >= limit:
            break
        if parse_label(row["true_label"])[0] in crops_of(chosen):
            continue
        if add(row):
            return chosen

    for row in right:
        if len(chosen) >= limit:
            break
        if id(row) in seen:
            continue
        add(row)
    return chosen[:limit]


def save_example_images(items: list[dict]) -> None:
    """Кладёт несколько фото в data/examples, чтобы predict работал без датасета."""
    EXAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    manifest = []
    for index, item in enumerate(items, start=1):
        crop, disease, _ = parse_label(item["true_label"])
        slug = f"{crop}_{disease}".lower().replace(" ", "_").replace(",", "")
        slug = "".join(char if char.isalnum() or char == "_" else "" for char in slug)
        filename = f"{index:02d}_{slug}.jpg"
        path = EXAMPLES_DIR / filename
        open_rgb(item["image"]).save(path, quality=90)
        manifest.append({"file": filename, "label": item["true_label"]})
    (EXAMPLES_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def run_evaluation(
    dataset_id: str = DATASET_ID,
    split: str = "test",
    per_class: int = DEFAULT_PER_CLASS,
    seed: int = DEFAULT_SEED,
    batch_size: int = DEFAULT_BATCH_SIZE,
    threshold: float = ALERT_THRESHOLD,
    save: bool = True,
) -> dict:
    """Считает accuracy и F1, строит рисунки и при ``save`` пишет ``reports/``."""
    print(f"Данные: {dataset_id}, срез {split}")
    rows = load_rows(dataset_id, split)
    sample = stratified_sample(rows, per_class, seed)
    if not sample:
        raise RuntimeError("Выборка пустая. Проверьте имя датасета и срез.")

    print(f"В срезе {len(rows)} фото, в оценке {len(sample)}")
    print(f"Модель: {MODEL_ID}")
    classifier = get_classifier()
    labels = class_names(classifier)
    known = set(labels)
    unknown = sorted({row["label"] for row in sample} - known)
    if unknown:
        raise RuntimeError("В данных есть классы, которых нет у модели: " + ", ".join(unknown))

    images = [open_rgb(row["image"]) for row in sample]
    predicted = _predict_batch(images, classifier, batch_size)

    records = []
    for row, image, pred in zip(sample, images, predicted):
        records.append(
            {
                "image": image,
                "true_label": row["label"],
                "pred_label": pred["label"],
                "confidence": pred["confidence"],
            }
        )

    y_true = [row["true_label"] for row in records]
    y_pred = [row["pred_label"] for row in records]
    present = [label for label in labels if label in set(y_true)]
    report_text = classification_report(
        y_true, y_pred, labels=present, zero_division=0, digits=3
    )
    alerts = 0
    uncertain = 0
    for row in records:
        single = predict_image_from_row(row, threshold)
        alerts += int(single["alert"])
        uncertain += int(single["uncertain"])

    metrics = {
        "model_id": MODEL_ID,
        "dataset_id": dataset_id,
        "split": split,
        "per_class_limit": per_class,
        "seed": seed,
        "n_images": len(records),
        "n_classes": len(present),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, labels=present, average="macro", zero_division=0),
        "weighted_f1": f1_score(
            y_true, y_pred, labels=present, average="weighted", zero_division=0
        ),
        "alert_threshold": threshold,
        "n_alerts": alerts,
        "n_uncertain": uncertain,
    }

    examples = select_examples(records)
    result = {
        "metrics": metrics,
        "report_text": report_text,
        "y_true": y_true,
        "y_pred": y_pred,
        "labels": present,
        "examples": examples,
        "records": records,
    }

    if save:
        _write_reports(result)
        save_example_images(examples)
    return result


def predict_image_from_row(row: dict, threshold: float) -> dict:
    """Решение об оповещении по уже посчитанному лучшему классу."""
    _, _, is_healthy = parse_label(row["pred_label"])
    uncertain = row["confidence"] < threshold
    return {
        "alert": (not is_healthy) and not uncertain,
        "uncertain": uncertain,
    }


def _write_reports(result: dict) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = REPORTS_DIR / "metrics.json"
    metrics_path.write_text(
        json.dumps(result["metrics"], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (REPORTS_DIR / "classification_report.txt").write_text(
        result["report_text"],
        encoding="utf-8",
    )

    balance = plot_class_balance(result["y_true"])
    balance.savefig(REPORTS_DIR / "class_balance.png", dpi=140)
    confusion = plot_confusion_matrix(result["y_true"], result["y_pred"], result["labels"])
    confusion.savefig(REPORTS_DIR / "confusion_matrix.png", dpi=140)
    grid = plot_prediction_grid(result["examples"])
    grid.savefig(REPORTS_DIR / "examples.png", dpi=140)

    import matplotlib.pyplot as plt

    plt.close(balance)
    plt.close(confusion)
    plt.close(grid)

    metrics = result["metrics"]
    summary = (
        f"Модель: {metrics['model_id']}\n"
        f"Данные: {metrics['dataset_id']} ({metrics['split']})\n"
        f"Фото: {metrics['n_images']}, классов: {metrics['n_classes']}\n"
        f"Accuracy: {metrics['accuracy']:.3f}\n"
        f"Macro F1: {metrics['macro_f1']:.3f}\n"
        f"Weighted F1: {metrics['weighted_f1']:.3f}\n"
        f"Оповещений: {metrics['n_alerts']}, неуверенных: {metrics['n_uncertain']}\n"
    )
    (REPORTS_DIR / "summary.txt").write_text(summary, encoding="utf-8")
    print(summary)
    print(f"Отчёт записан в {REPORTS_DIR.relative_to(PROJECT_ROOT)}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Оценить готовую модель на выборке листьев.")
    parser.add_argument("--dataset", default=DATASET_ID)
    parser.add_argument("--split", default="test", choices=["train", "test", "all"])
    parser.add_argument("--per-class", type=int, default=DEFAULT_PER_CLASS)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--threshold", type=float, default=ALERT_THRESHOLD)
    args = parser.parse_args(argv)

    if args.dataset == FULL_DATASET_ID:
        print("Полный PlantVillage — это около 2 ГБ. Для обычной проверки хватает датасета по умолчанию.")

    run_evaluation(
        dataset_id=args.dataset,
        split=args.split,
        per_class=args.per_class,
        seed=args.seed,
        batch_size=args.batch_size,
        threshold=args.threshold,
        save=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
