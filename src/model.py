"""Загрузка готовой модели. Обучение здесь не выполняется."""

import os
import warnings

# Без этого Hugging Face печатает полосы загрузки и предупреждение про токен.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
warnings.filterwarnings("ignore", message=".*unauthenticated requests.*")
warnings.filterwarnings("ignore", message="IProgress not found.*")

from transformers import pipeline

from src.config import MODEL_ID

_classifier = None


def get_classifier():
    """Возвращает pipeline классификации изображений.

    Модель скачивается с Hugging Face при первом вызове и дальше
    переиспользуется внутри процесса.
    """
    global _classifier
    if _classifier is None:
        _classifier = pipeline(
            "image-classification",
            model=MODEL_ID,
            top_k=3,
        )
    return _classifier


def class_names(classifier=None) -> list[str]:
    """Имена 38 классов в порядке id модели."""
    classifier = classifier or get_classifier()
    id2label = classifier.model.config.id2label
    return [id2label[i] if i in id2label else id2label[str(i)] for i in range(len(id2label))]
