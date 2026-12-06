"""Модуль алгоритмов понижения частоты дискретизации (вариант 8)."""

from math import gcd
from typing import Tuple, Optional
import numpy as np
from scipy import signal


def downsample_naive(x: np.ndarray, fs_in: int, fs_out: int) -> np.ndarray:
    """
    Прямое прореживание без антиалиасингового фильтра.
    Для целого отношения fs_in / fs_out выполняется срез x[::q].
    Для дробного отношения (например, 44100 -> 16000) берётся ближайший отсчёт.
    """
    if fs_out >= fs_in:
        raise ValueError(f"Целевая частота ({fs_out} Гц) должна быть меньше исходной ({fs_in} Гц).")

    if fs_in % fs_out == 0:
        q = fs_in // fs_out
        return x[::q].copy()

    n_out = int(np.floor(x.size * fs_out / fs_in))
    idx = np.round(np.arange(n_out) * (fs_in / fs_out)).astype(int)
    idx = np.clip(idx, 0, x.size - 1)
    return x[idx].copy()


def downsample_decimate(
    x: np.ndarray, fs_in: int, fs_out: int, order: int = 8, ftype: str = "iir"
) -> np.ndarray:
    """
    Понижение частоты дискретизации с помощью scipy.signal.decimate.
    Если отношение fs_in / fs_out нецелое, предварительно выполняется апсемплинг до НОК,
    затем последовательная децимация.
    """
    if fs_out >= fs_in:
        raise ValueError(f"Целевая частота ({fs_out} Гц) должна быть меньше исходной ({fs_in} Гц).")

    if fs_in % fs_out == 0:
        q = fs_in // fs_out
        return signal.decimate(x, q, n=order, ftype=ftype, zero_phase=True)

    # Приведение дробного коэффициента к рациональной дроби up / down
    common = gcd(fs_in, fs_out)
    up = fs_out // common
    down = fs_in // common

    # Если коэффициент децимации слишком велик (> 13), разбиваем его на каскад
    x_up = np.zeros(x.size * up, dtype=np.float64)
    x_up[::up] = x * up

    # Фильтрация на промежуточной частоте перед прореживанием
    fs_mid = fs_in * up
    nyq_target = fs_out / 2.0
    sos = signal.cheby1(order, 0.05, nyq_target * 0.9, btype="low", fs=fs_mid, output="sos")
    x_filt = signal.sosfiltfilt(sos, x_up)
    return x_filt[::down].copy()


def downsample_resample_poly(
    x: np.ndarray, fs_in: int, fs_out: int, beta: float = 5.0, padtype: str = "line"
) -> np.ndarray:
    """
    Полифазная передискретизация с антиалиасинговым КИХ-фильтром (окно Кайзера с параметром beta).
    """
    if fs_out >= fs_in:
        raise ValueError(f"Целевая частота ({fs_out} Гц) должна быть меньше исходной ({fs_in} Гц).")

    common = gcd(fs_in, fs_out)
    up = fs_out // common
    down = fs_in // common
    return signal.resample_poly(x, up=up, down=down, window=("kaiser", beta), padtype=padtype)


def get_antialias_filter_response(
    fs_in: int, fs_out: int, method: str = "resample_poly", param: float = 5.0
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """
    Рассчитывает АЧХ эквивалентного антиалиасингового фильтра нижних частот.
    """
    nyq_target = fs_out / 2.0
    if method == "decimate":
        order = int(param)
        sos = signal.cheby1(order, 0.05, nyq_target * 0.85, btype="low", fs=fs_in, output="sos")
        w, h = signal.sosfreqz(sos, worN=4096, fs=fs_in)
        info = {
            "type": f"БИХ Чебышева 1-го рода (decimate), порядок {order}",
            "cutoff_hz": round(nyq_target * 0.85, 1),
        }
    else:
        # КИХ-фильтр, аналогичный используемому в resample_poly
        common = gcd(fs_in, fs_out)
        up = fs_out // common
        down = fs_in // common
        max_rate = max(up, down)
        numtaps = 2 * 10 * max_rate + 1
        # Ограничим число отводов для расчёта АЧХ на исходной сетке частот
        taps_in = min(201, max(31, int(20 * (fs_in / fs_out)) | 1))
        fir = signal.firwin(taps_in, nyq_target * 0.9, window=("kaiser", float(param)), fs=fs_in)
        w, h = signal.freqz(fir, worN=4096, fs=fs_in)
        info = {
            "type": f"КИХ с окном Кайзера (resample_poly, beta={param}), отводов={taps_in}",
            "cutoff_hz": round(nyq_target * 0.9, 1),
        }

    db = 20.0 * np.log10(np.abs(h) + 1e-12)
    stop_mask = w >= nyq_target
    attenuation = float(-np.max(db[stop_mask])) if np.any(stop_mask) else 0.0
    info["stopband_attenuation_db"] = round(attenuation, 1)
    return w, db, info