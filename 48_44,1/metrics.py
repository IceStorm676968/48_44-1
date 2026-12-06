"""Модуль вычисления временных, спектральных характеристик и уровня алиасинга."""

from typing import Dict
import numpy as np
from scipy import signal


def analyze_signal_stats(x: np.ndarray, fs: int) -> Dict[str, float | bool]:
    """
    Вычисляет базовые параметры сигнала (Часть А).
    """
    peak = float(np.max(np.abs(x)))
    rms = float(np.sqrt(np.mean(x ** 2)))
    peak_dbfs = float(20.0 * np.log10(peak + 1e-12))
    rms_dbfs = float(20.0 * np.log10(rms + 1e-12))
    crest_factor = float(peak / (rms + 1e-12))
    has_clipping = bool(peak >= 0.999)

    return {
        "peak": round(peak, 4),
        "peak_dbfs": round(peak_dbfs, 2),
        "rms": round(rms, 4),
        "rms_dbfs": round(rms_dbfs, 2),
        "crest_factor": round(crest_factor, 2),
        "has_clipping": has_clipping,
    }


def compute_snr_db(ref: np.ndarray, test: np.ndarray) -> float:
    """
    Вычисляет отношение сигнал/шум (SNR) в дБ относительно эталонного сигнала.
    """
    n = min(ref.size, test.size)
    # Отбрасываем краевые переходные процессы (5% от длины)
    edge = max(1, int(0.05 * n))
    r_seg = ref[edge : n - edge]
    t_seg = test[edge : n - edge]

    err = t_seg - r_seg
    p_sig = float(np.sum(r_seg ** 2))
    p_err = float(np.sum(err ** 2)) + 1e-20
    return float(10.0 * np.log10(p_sig / p_err))


def measure_aliasing_level_db(
    x_orig: np.ndarray, fs_in: int, y_down: np.ndarray, fs_out: int
) -> Dict[str, float]:
    """
    Количественно оценивает уровень наложенных (алиасинговых) составляющих в дБ.
    Эталоном служит сигнал после идеального/высокоточного подавления частот выше fs_out / 2
    с помощью фильтра Баттерворта высокого порядка (sosfiltfilt) с последующим прореживанием.
    """
    nyq_out = fs_out / 2.0
    # Эталонная фильтрация перед децимацией (подавление всего, что выше 0.92 * Nyquist)
    sos_ref = signal.butter(12, nyq_out * 0.92, btype="low", fs=fs_in, output="sos")
    x_clean_band = signal.sosfiltfilt(sos_ref, x_orig)

    # Приводим эталон к целевой сетке отсчётов с помощью эталонной полифазной передискретизации
    from math import gcd
    g = gcd(fs_in, fs_out)
    y_ref = signal.resample_poly(x_clean_band, up=fs_out // g, down=fs_in // g, window=("kaiser", 14.0))

    n = min(y_ref.size, y_down.size)
    edge = max(1, int(0.05 * n))
    ref_seg = y_ref[edge : n - edge]
    tst_seg = y_down[edge : n - edge]

    # Ошибка = наложенные составляющие + искажения в полосе пропускания
    alias_err = tst_seg - ref_seg
    rms_alias = float(np.sqrt(np.mean(alias_err ** 2)) + 1e-12)
    rms_sig = float(np.sqrt(np.mean(ref_seg ** 2)) + 1e-12)

    alias_level_dbfs = float(20.0 * np.log10(rms_alias))
    snr_aliasing_db = float(20.0 * np.log10(rms_sig / rms_alias))

    # Дополнительно: спектральный пик наложенных частот (максимум разностного спектра)
    w = signal.get_window("hann", ref_seg.size)
    spec_err = 2.0 * np.abs(np.fft.rfft(alias_err * w)) / np.sum(w)
    max_alias_spur_dbfs = float(20.0 * np.log10(np.max(spec_err) + 1e-12))

    return {
        "alias_rms_dbfs": round(alias_level_dbfs, 2),
        "alias_max_spur_dbfs": round(max_alias_spur_dbfs, 2),
        "snr_db": round(snr_aliasing_db, 2),
    }