"""Параметры прототипа: модель, данные и порог оповещения."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS_DIR = PROJECT_ROOT / "reports"
EXAMPLES_DIR = PROJECT_ROOT / "data" / "examples"

# Готовая MobileNetV2, дообученная на 38 классах PlantVillage.
MODEL_ID = "neghani/plantvillage-mobilenetv2"

# Компактная выборка тех же 38 классов (~50 фото на класс, есть train/test).
# Полный PlantVillage подключается флагом --dataset и весит около 2 ГБ.
DATASET_ID = "geraldmc/plantvillage-tiny"
DATASET_REVISION = "v0.1.0"
FULL_DATASET_ID = "mohanty/PlantVillage"

# Ниже этого порога автоматическое оповещение не поднимаем:
# модель слишком не уверена, чтобы звать специалиста.
ALERT_THRESHOLD = 0.5

DEFAULT_PER_CLASS = 15
DEFAULT_SEED = 42
DEFAULT_BATCH_SIZE = 16


def parse_label(label: str) -> tuple[str, str, bool]:
    """Разбирает метку вида ``Tomato___Early_blight``.

    Возвращает культуру, болезнь в читаемом виде и флаг «лист здоровый».
    """
    if "___" in label:
        crop_raw, disease_raw = label.split("___", 1)
    else:
        crop_raw, disease_raw = label, label

    crop = crop_raw.replace("_", " ").strip()
    disease = disease_raw.replace("_", " ").strip()
    is_healthy = disease.lower() == "healthy"
    return crop, disease, is_healthy


def short_label(label: str) -> str:
    """Короткая подпись для графиков: «Tomato: Early blight»."""
    crop, disease, _ = parse_label(label)
    return f"{crop}: {disease}"
