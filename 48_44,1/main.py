"""
Лабораторная работа № 19. Вариант 8.
Понижение частоты дискретизации до 16 и 8 кГц: прореживание, decimate, resample_poly.
"""

import argparse
import sys
import time
from pathlib import Path
import pandas as pd

from audioio import load_wav, save_wav
from synth import generate_test_signals
from processing import (
    downsample_naive,
    downsample_decimate,
    downsample_resample_poly,
    get_antialias_filter_response,
)
from metrics import analyze_signal_stats, measure_aliasing_level_db
from plots import (
    plot_part_a_analysis,
    plot_filter_responses,
    plot_comparison_methods,
    plot_experiments_summary,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ЛР №19 (Вариант 8): Исследование методов понижения частоты дискретизации."
    )
    parser.add_argument(
        "--input",
        type=str,
        default="sounds",
        help="Путь к входному WAV-файлу или каталогу с WAV-файлами (по умолчанию: sounds).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="results",
        help="Каталог для сохранения результатов (по умолчанию: results).",
    )
    parser.add_argument(
        "--method",
        type=str,
        choices=["all", "naive", "decimate", "resample_poly"],
        default="all",
        help="Метод передискретизации для одиночного запуска (по умолчанию: all).",
    )
    parser.add_argument(
        "--target-fs",
        type=int,
        nargs="+",
        default=[16000, 8000],
        help="Целевые частоты дискретизации в Гц (по умолчанию: 16000 8000).",
    )
    parser.add_argument(
        "--order",
        type=int,
        default=8,
        help="Порядок БИХ-фильтра для decimate (по умолчанию: 8).",
    )
    parser.add_argument(
        "--beta",
        type=float,
        default=5.0,
        help="Параметр окна Кайзера beta для resample_poly (по умолчанию: 5.0).",
    )
    parser.add_argument(
        "--generate-synth",
        action="store_true",
        help="Сгенерировать синтетические тестовые файлы перед запуском.",
    )
    return parser.parse_args()


def collect_input_files(input_path: Path, generate_synth: bool) -> list[Path]:
    if generate_synth:
        target_dir = input_path if (input_path.suffix == "" and not input_path.is_file()) else Path("sounds")
        target_dir.mkdir(parents=True, exist_ok=True)
        generate_test_signals(target_dir)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Указанный путь не существует: {input_path}. "
            "Создайте папку 'sounds', положите туда .wav файлы или запустите с ключом --generate-synth."
        )

    if input_path.is_file():
        return [input_path]

    files = sorted(input_path.glob("*.wav"))
    if not files:
        raise FileNotFoundError(
            f"В каталоге '{input_path}' не найдено ни одного WAV-файла. "
            "Добавьте файлы или запустите программу с ключом --generate-synth."
        )
    return files

def run_pipeline(args: argparse.Namespace) -> None:
    in_path = Path(args.input)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = collect_input_files(in_path, args.generate_synth)
    experiments_records = []

    for wav_path in files:
        print(f"\n{'='*60}\nОбработка файла: {wav_path.name}\n{'='*60}")
        fs_in, x, meta = load_wav(wav_path, mono=True)

        if meta["duration_s"] > 600:
            print(f"[ПРЕДУПРЕЖДЕНИЕ] Длительность файла {meta['duration_s']:.1f} с (> 10 мин). Возможен высокий расход ОЗУ.")

        # --- ЧАСТЬ А: Анализ исходного сигнала ---
        stats = analyze_signal_stats(x, fs_in)
        info_lines = [
            f"Файл: {meta['filename']}",
            f"Частота дискретизации: {meta['fs']} Гц",
            f"Исходный тип данных: {meta['dtype']}",
            f"Число каналов: {meta['channels']}",
            f"Длительность: {meta['duration_s']:.3f} с ({meta['samples']} отсч.)",
            f"Пиковый уровень: {stats['peak']} ({stats['peak_dbfs']} дБFS)",
            f"Уровень RMS: {stats['rms']} ({stats['rms_dbfs']} дБFS)",
            f"Пик-фактор: {stats['crest_factor']}",
            f"Перегрузка (клиппинг): {'ДА' if stats['has_clipping'] else 'НЕТ'}",
        ]
        info_text = "\n".join(info_lines)
        print(info_text)
        (out_dir / f"{wav_path.stem}_info.txt").write_text(info_text, encoding="utf-8")

        plot_part_a_analysis(
            x, fs_in, wav_path.name, out_dir / f"{wav_path.stem}_partA_analysis.png"
        )

        # --- ЧАСТЬ Б: Понижение частоты дискретизации до 16 и 8 кГц ---
        for fs_out in args.target_fs:
            if fs_out >= fs_in:
                raise ValueError(f"Целевая частота {fs_out} Гц >= исходной {fs_in} Гц.")

            # Сохранение графиков АЧХ фильтров
            w_dec, db_dec, info_dec = get_antialias_filter_response(fs_in, fs_out, "decimate", args.order)
            w_pol, db_pol, info_pol = get_antialias_filter_response(fs_in, fs_out, "resample_poly", args.beta)
            plot_filter_responses(
                {info_dec["type"]: (w_dec, db_dec), info_pol["type"]: (w_pol, db_pol)},
                nyq_out=fs_out / 2.0,
                out_path=out_dir / f"{wav_path.stem}_filters_ach_{fs_out}Hz.png",
            )

            # Запуск трёх методов с базовыми параметрами
            methods_to_run = {
                "naive": lambda sig: downsample_naive(sig, fs_in, fs_out),
                "decimate": lambda sig: downsample_decimate(sig, fs_in, fs_out, order=args.order),
                "resample_poly": lambda sig: downsample_resample_poly(sig, fs_in, fs_out, beta=args.beta),
            }

            comp_signals = {"Исходный": (x, fs_in)}
            print(f"\n--- Целевая частота: {fs_out} Гц (Найквист = {fs_out/2:.0f} Гц) ---")

            for m_name, func in methods_to_run.items():
                if args.method != "all" and args.method != m_name:
                    continue

                t0 = time.perf_counter()
                y_down = func(x)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0

                save_wav(out_dir / f"{wav_path.stem}_{m_name}_{fs_out}Hz.wav", fs_out, y_down)
                m_res = measure_aliasing_level_db(x, fs_in, y_down, fs_out)

                print(
                    f"Метод {m_name:14s} | время: {elapsed_ms:6.2f} мс | "
                    f"SNR (подавл. алиасинга): {m_res['snr_db']:6.2f} дБ | "
                    f"макс. налож. пик: {m_res['alias_max_spur_dbfs']:6.2f} дБFS"
                )
                comp_signals[m_name] = (y_down, fs_out)

            if len(comp_signals) > 1:
                plot_comparison_methods(
                    comp_signals,
                    fs_target=fs_out,
                    base_name=wav_path.name,
                    out_path=out_dir / f"{wav_path.stem}_compare_{fs_out}Hz.png",
                )

            # --- ЧАСТЬ В: Исследование параметров (>= 3 значения каждого параметра) ---
            # 1) Без фильтра (базовая линия)
            t0 = time.perf_counter()
            y_n = downsample_naive(x, fs_in, fs_out)
            t_n = (time.perf_counter() - t0) * 1000.0
            res_n = measure_aliasing_level_db(x, fs_in, y_n, fs_out)
            experiments_records.append({
                "file": wav_path.name, "fs_in": fs_in, "fs_out": fs_out,
                "method": "naive", "param_name": "none", "param_value": 0,
                "exec_time_ms": round(t_n, 3), **res_n
            })

            # 2) Исследование порядка БИХ-фильтра в decimate: order in [4, 6, 8, 10]
            for ord_val in (4, 6, 8, 10):
                t0 = time.perf_counter()
                y_d = downsample_decimate(x, fs_in, fs_out, order=ord_val)
                t_d = (time.perf_counter() - t0) * 1000.0
                res_d = measure_aliasing_level_db(x, fs_in, y_d, fs_out)
                experiments_records.append({
                    "file": wav_path.name, "fs_in": fs_in, "fs_out": fs_out,
                    "method": "decimate", "param_name": "order", "param_value": ord_val,
                    "exec_time_ms": round(t_d, 3), **res_d
                })

            # 3) Исследование параметра окна Кайзера в resample_poly: beta in [2.0, 5.0, 8.6, 12.0]
            for beta_val in (2.0, 5.0, 8.6, 12.0):
                t0 = time.perf_counter()
                y_p = downsample_resample_poly(x, fs_in, fs_out, beta=beta_val)
                t_p = (time.perf_counter() - t0) * 1000.0
                res_p = measure_aliasing_level_db(x, fs_in, y_p, fs_out)
                experiments_records.append({
                    "file": wav_path.name, "fs_in": fs_in, "fs_out": fs_out,
                    "method": "resample_poly", "param_name": "beta", "param_value": beta_val,
                    "exec_time_ms": round(t_p, 3), **res_p
                })

    # Сохранение сводной таблицы CSV и графиков исследования (Часть В)
    csv_path = out_dir / "experiments.csv"
    df_exp = pd.DataFrame(experiments_records)
    df_exp.to_csv(csv_path, index=False, encoding="utf-8-sig")
    plot_experiments_summary(csv_path, out_dir / "partC_experiments_summary.png")
    print(f"\nГотово! Все результаты, графики и таблица {csv_path.name} сохранены в '{out_dir}'.")


if __name__ == "__main__":
    try:
        cli_args = parse_args()
        run_pipeline(cli_args)
    except Exception as exc:
        print(f"[ОШИБКА] {exc}", file=sys.stderr)
        sys.exit(1)