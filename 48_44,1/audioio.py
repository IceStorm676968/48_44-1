"""Модуль чтения и записи звуковых файлов с проверкой корректности данных."""

from pathlib import Path
from typing import Tuple, Dict, Any
import warnings
import numpy as np
from scipy.io import wavfile


def load_wav(path: str | Path, mono: bool = True) -> Tuple[int, np.ndarray, Dict[str, Any]]:
    """
    Читает WAV-файл любой разрядности, нормирует отсчёты в [-1.0, 1.0] и возвращает метаданные.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Файл не найден: {file_path}")
    if file_path.suffix.lower() != ".wav":
        raise ValueError(f"Неподдерживаемый формат файла (ожидается .wav): {file_path.suffix}")

    fs, data = wavfile.read(str(file_path))
    orig_dtype = str(data.dtype)
    channels = 1 if data.ndim == 1 else data.shape[1]

    if data.size == 0:
        raise ValueError(f"Файл {file_path} пуст.")

    x = data.astype(np.float64)
    if np.issubdtype(data.dtype, np.integer):
        max_val = float(np.iinfo(data.dtype).max)
        x /= max_val

    if mono and x.ndim == 2:
        x = x.mean(axis=1)

    meta = {
        "filename": file_path.name,
        "fs": int(fs),
        "dtype": orig_dtype,
        "channels": int(channels),
        "samples": int(x.size),
        "duration_s": float(x.size / fs),
    }
    return int(fs), x, meta


def save_wav(path: str | Path, fs: int, x: np.ndarray, bits: int = 16) -> Path:
    """
    Сохраняет сигнал в WAV-файл с предварительной проверкой и защитой от перегрузки.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    peak = float(np.max(np.abs(x))) if x.size > 0 else 0.0
    if peak > 1.0:
        warnings.warn(
            f"Обнаружена перегрузка сигнала (пик = {peak:.3f} > 1.0) при записи {out_path.name}. "
            "Выполнено ограничение диапазона [-1.0, 1.0].",
            UserWarning,
        )
        x_safe = np.clip(x, -1.0, 1.0)
    else:
        x_safe = x.copy()

    if bits == 16:
        data = np.round(x_safe * 32767.0).astype(np.int16)
    else:
        data = x_safe.astype(np.float32)

    wavfile.write(str(out_path), int(fs), data)
    return out_path