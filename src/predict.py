"""Предсказание по одному фото листа и решение об оповещении."""

import argparse
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from src.config import ALERT_THRESHOLD, parse_label
from src.model import get_classifier


@dataclass
class Prediction:
    label: str
    crop: str
    disease: str
    is_healthy: bool
    confidence: float
    top3: list[tuple[str, float]]
    alert: bool
    uncertain: bool


def open_rgb(source) -> Image.Image:
    """Открывает файл или приводит уже загруженную картинку к RGB."""
    if isinstance(source, (str, Path)):
        image = Image.open(source)
    else:
        image = source
    return image.convert("RGB")


def predict_image(source, classifier=None, threshold: float = ALERT_THRESHOLD) -> Prediction:
    """Классифицирует один лист.

    Оповещение включается только если модель видит болезнь
    и уверенность не ниже порога. Низкая уверенность — отдельный случай:
    снимок лучше переснять, а не слать тревогу.
    """
    classifier = classifier or get_classifier()
    image = open_rgb(source)
    scores = classifier(image)
    # pipeline иногда оборачивает одну картинку в лишний список
    if scores and isinstance(scores[0], list):
        scores = scores[0]

    top3 = [(item["label"], float(item["score"])) for item in scores[:3]]
    label, confidence = top3[0]
    crop, disease, is_healthy = parse_label(label)
    uncertain = confidence < threshold
    alert = (not is_healthy) and not uncertain
    return Prediction(
        label=label,
        crop=crop,
        disease=disease,
        is_healthy=is_healthy,
        confidence=confidence,
        top3=top3,
        alert=alert,
        uncertain=uncertain,
    )


def format_prediction(prediction: Prediction, source: str | None = None) -> str:
    """Текстовый отчёт по одному снимку."""
    lines = []
    if source:
        lines.append(f"Файл: {source}")
    lines.append(f"Класс: {prediction.label}")
    lines.append(f"Культура: {prediction.crop}")
    state = "здоровый лист" if prediction.is_healthy else prediction.disease
    lines.append(f"Состояние: {state}")
    lines.append(f"Уверенность: {prediction.confidence * 100:.2f}%")
    if prediction.alert:
        lines.append("Оповещение: да — возможная болезнь, снимок стоит показать специалисту")
    elif prediction.uncertain:
        lines.append("Оповещение: нет — уверенность ниже порога, нужен более чёткий снимок")
    else:
        lines.append("Оповещение: нет — модель считает лист здоровым")
    lines.append("Топ-3:")
    for index, (label, score) in enumerate(prediction.top3, start=1):
        lines.append(f"  {index}. {label} — {score * 100:.2f}%")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Определить культуру и болезнь по фотографии листа."
    )
    parser.add_argument("image", type=Path, help="Путь к JPEG или PNG")
    parser.add_argument(
        "--threshold",
        type=float,
        default=ALERT_THRESHOLD,
        help="Порог уверенности для оповещения (по умолчанию 0.5)",
    )
    args = parser.parse_args(argv)

    if not args.image.is_file():
        print(f"Файл не найден: {args.image}")
        return 1

    prediction = predict_image(args.image, threshold=args.threshold)
    print(format_prediction(prediction, str(args.image)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
