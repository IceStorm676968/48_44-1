"""Модуль синтеза тестовых звуковых сигналов для исследования передискретизации."""

from pathlib import Path
import numpy as np
from audioio import save_wav


def generate_test_signals(out_dir: str | Path = "sounds", seed: int = 42) -> list[Path]:
    """
    Создаёт набор тестовых сигналов:
    1) chirp_48k.wav — ЛЧМ-сигнал (100 Гц -> 20 кГц, fs = 48000 Гц) для наблюдения алиасинга;
    2) multitone_44k1.wav — полигармонический сигнал с известными ВЧ-составляющими (fs = 44100 Гц)
       для точного измерения уровня наложенных частот.
    """
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    created = []

    # 1. ЛЧМ-сигнал 48 кГц (от 100 Гц до 20000 Гц, длительность 2.0 с)
    fs1 = 48000
    dur1 = 2.0
    t1 = np.arange(int(fs1 * dur1)) / fs1
    f0, f1 = 100.0, 20000.0
    k = (f1 - f0) / dur1
    chirp = 0.7 * np.sin(2.0 * np.pi * (f0 * t1 + 0.5 * k * (t1 ** 2)))
    p1 = save_wav(out_path / "chirp_48k.wav", fs1, chirp, bits=16)
    created.append(p1)

    # 2. Полигармонический сигнал 44.1 кГц (полезные тоны до 3 кГц + ВЧ-составляющие 10 и 14 кГц)
    fs2 = 44100
    dur2 = 2.0
    t2 = np.arange(int(fs2 * dur2)) / fs2
    # Полезные составляющие (< 4 кГц, остаются ниже частоты Найквиста для 8 и 16 кГц)
    low_tones = (
        0.35 * np.sin(2.0 * np.pi * 440.0 * t2)
        + 0.25 * np.sin(2.0 * np.pi * 1200.0 * t2)
        + 0.20 * np.sin(2.0 * np.pi * 2500.0 * t2)
    )
    # Высокочастотные составляющие (> 8 кГц, при децимации без ФНЧ вызывают алиасинг)
    high_tones = (
        0.15 * np.sin(2.0 * np.pi * 10000.0 * t2)
        + 0.15 * np.sin(2.0 * np.pi * 14000.0 * t2)
    )
    noise = 0.005 * rng.standard_normal(t2.size)
    sig_44k = low_tones + high_tones + noise
    p2 = save_wav(out_path / "multitone_44k1.wav", fs2, sig_44k, bits=16)
    created.append(p2)

    return created