"""Модуль построения графиков для отчёта (в формате PNG с подписями осей)."""

from pathlib import Path
from typing import Dict
import numpy as np
import pandas as pd
from scipy import signal
import matplotlib.pyplot as plt


def _compute_spectrum_db(x: np.ndarray, fs: int) -> tuple[np.ndarray, np.ndarray]:
    """Вычисляет амплитудный спектр с окном Ханна в дБFS."""
    n = min(x.size, 8192)
    frag = x[:n]
    w = signal.get_window("hann", n)
    spec = np.fft.rfft(frag * w)
    mag = 2.0 * np.abs(spec) / np.sum(w)
    db = 20.0 * np.log10(mag + 1e-12)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    return freqs, db


def plot_part_a_analysis(x: np.ndarray, fs: int, title: str, out_path: Path) -> None:
    """
    Часть А: осциллограмма (весь сигнал и фрагмент 10 мс), амплитудный спектр и спектрограмма.
    """
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    t = np.arange(x.size) / fs

    # 1. Вся осциллограмма
    ax[0, 0].plot(t, x, color="k", lw=0.4)
    ax[0, 0].set_title("Осциллограмма (весь сигнал)")
    ax[0, 0].set_xlabel("Время, с")
    ax[0, 0].set_ylabel("Амплитуда")
    ax[0, 0].set_ylim(-1.05, 1.05)
    ax[0, 0].grid(True, alpha=0.3)

    # 2. Фрагмент 10 мс
    n_frag = min(x.size, int(0.010 * fs))
    ax[0, 1].plot(t[:n_frag] * 1e3, x[:n_frag], "k.-", lw=0.8, markersize=3)
    ax[0, 1].set_title("Фрагмент сигнала (10 мс)")
    ax[0, 1].set_xlabel("Время, мс")
    ax[0, 1].set_ylabel("Амплитуда")
    ax[0, 1].set_ylim(-1.05, 1.05)
    ax[0, 1].grid(True, alpha=0.3)

    # 3. Амплитудный спектр (окно Ханна)
    freqs, db = _compute_spectrum_db(x, fs)
    ax[1, 0].plot(freqs, db, color="k", lw=0.7)
    ax[1, 0].set_title("Амплитудный спектр (окно Ханна)")
    ax[1, 0].set_xlabel("Частота, Гц")
    ax[1, 0].set_ylabel("Уровень, дБFS")
    ax[1, 0].set_ylim(-110, 5)
    ax[1, 0].grid(True, alpha=0.3)

    # 4. Спектрограмма (окно ~20 мс, перекрытие 75%)
    nperseg = 1024 if fs >= 32000 else 512
    f_stft, t_stft, sxx = signal.spectrogram(
        x, fs, window="hann", nperseg=nperseg, noverlap=nperseg * 3 // 4
    )
    s_db = 10.0 * np.log10(sxx + 1e-12)
    ax[1, 1].pcolormesh(t_stft, f_stft, s_db, cmap="gray_r", vmin=s_db.max() - 80, shading="auto")
    ax[1, 1].set_title(f"Спектрограмма (окно {nperseg} отсч.)")
    ax[1, 1].set_xlabel("Время, с")
    ax[1, 1].set_ylabel("Частота, Гц")

    fig.suptitle(f"Анализ исходного сигнала: {title} (fs = {fs} Гц)", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_filter_responses(responses: Dict[str, tuple[np.ndarray, np.ndarray]], nyq_out: float, out_path: Path) -> None:
    """
    Строит сравнительные АЧХ антиалиасинговых фильтров для decimate и resample_poly.
    """
    fig, ax = plt.subplots(figsize=(9, 4.5))
    styles = ["k-", "k--", "k:", "k-."]
    for (label, (w, db)), st in zip(responses.items(), styles):
        ax.plot(w, db, st, lw=1.2, label=label)

    ax.axvline(nyq_out, color="gray", linestyle="--", lw=1.0, label=f"Частота Найквиста ({nyq_out:.0f} Гц)")
    ax.axhline(-3.0, color="gray", linestyle=":", lw=0.8)
    ax.set_title("АЧХ антиалиасинговых фильтров нижних частот")
    ax.set_xlabel("Частота, Гц")
    ax.set_ylabel("Коэффициент передачи, дБ")
    ax.set_ylim(-100, 5)
    ax.set_xlim(0, min(24000, nyq_out * 3))
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_comparison_methods(
    signals_dict: Dict[str, tuple[np.ndarray, int]], fs_target: int, base_name: str, out_path: Path
) -> None:
    """
    Сравнение методов децимации (исходный, прореживание, decimate, resample_poly)
    по спектрам и спектрограммам при одинаковых масштабах осей.
    """
    cols = len(signals_dict)
    fig, ax = plt.subplots(2, cols, figsize=(4.2 * cols, 7.5))
    nyq_target = fs_target / 2.0

    for idx, (label, (sig, fs)) in enumerate(signals_dict.items()):
        # Верхний ряд: амплитудные спектры в полосе [0, fs_target / 2]
        freqs, db = _compute_spectrum_db(sig, fs)
        ax[0, idx].plot(freqs, db, color="k", lw=0.7)
        ax[0, idx].set_title(f"{label}\n(fs={fs} Гц)")
        ax[0, idx].set_xlabel("Частота, Гц")
        if idx == 0:
            ax[0, idx].set_ylabel("Уровень, дБFS")
        ax[0, idx].set_xlim(0, nyq_target)
        ax[0, idx].set_ylim(-100, 5)
        ax[0, idx].grid(True, alpha=0.3)

        # Нижний ряд: спектрограммы в полосе [0, fs_target / 2]
        nperseg = max(128, int(0.025 * fs))
        f_stft, t_stft, sxx = signal.spectrogram(
            sig, fs, window="hann", nperseg=nperseg, noverlap=nperseg * 3 // 4
        )
        s_db = 10.0 * np.log10(sxx + 1e-12)
        ax[1, idx].pcolormesh(t_stft, f_stft, s_db, cmap="gray_r", vmin=-85, vmax=-10, shading="auto")
        ax[1, idx].set_xlabel("Время, с")
        if idx == 0:
            ax[1, idx].set_ylabel("Частота, Гц")
        ax[1, idx].set_ylim(0, nyq_target)

    fig.suptitle(f"Сравнение методов передискретизации до {fs_target} Гц ({base_name})", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def plot_experiments_summary(csv_path: Path, out_path: Path) -> None:
    """
    Строит графики зависимости уровня наложенных составляющих (SNR) и времени работы
    от параметров алгоритмов по таблице CSV (Часть В).
    """
    df = pd.read_csv(csv_path)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))

    # График 1: Зависимость SNR (подавления алиасинга) от параметра фильтра
    for (method, fs_out), grp in df.groupby(["method", "fs_out"]):
        if method == "naive":
            continue
        grp_mean = grp.groupby("param_value", as_index=False)["snr_db"].mean()
        ax[0].plot(
            grp_mean["param_value"],
            grp_mean["snr_db"],
            marker="o",
            lw=1.3,
            label=f"{method} (fs={fs_out} Гц)",
        )
    ax[0].set_title("Качество подавления алиасинга (SNR)")
    ax[0].set_xlabel("Параметр фильтра (порядок IIR / beta Кайзера)")
    ax[0].set_ylabel("SNR относительно эталона, дБ")
    ax[0].grid(True, alpha=0.3)
    ax[0].legend(fontsize=8)

    # График 2: Среднее время выполнения методов
    time_summary = df.groupby(["method", "fs_out"], as_index=False)["exec_time_ms"].mean()
    labels = [f"{r['method']}\n({r['fs_out']} Гц)" for _, r in time_summary.iterrows()]
    ax[1].bar(labels, time_summary["exec_time_ms"], color="dimgray", edgecolor="black")
    ax[1].set_title("Среднее время обработки сигнала")
    ax[1].set_ylabel("Время выполнения, мс")
    ax[1].tick_params(axis="x", rotation=25)
    ax[1].grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)