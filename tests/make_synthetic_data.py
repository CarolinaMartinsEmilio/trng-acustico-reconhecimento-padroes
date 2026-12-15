import argparse
from pathlib import Path

import numpy as np
import pandas as pd

# mediana de p1 por nível (aproximação da sessão continua1)
DB_PTS = [25, 30, 45, 60, 72, 77, 81, 83, 85, 87, 89, 91, 93, 95, 99, 103, 110, 115]
P1_PTS = [.541, .541, .545, .547, .548, .546, .539, .531, .517, .501, .452, .431, .4125, .388, .380, .357, .350, .33]


def simulate(n, seed, shift_db):
    rng = np.random.default_rng(seed)
    db = np.empty(n)
    i, cur = 0, 50.0
    while i < n:
        dur = int(rng.integers(40, 400))
        tgt = float(rng.choice([35, 45, 60, 75, 85, 90, 95, 100, 105])) + rng.normal(0, 3)
        m = min(dur, n - i)
        db[i:i + m] = np.linspace(cur, tgt, m) + rng.normal(0, 0.8, m)
        i += m
        cur = tgt
    db = np.clip(db, 25, 114)
    n_bits = 2500
    p_mean = np.interp(db + shift_db, DB_PTS, P1_PTS)
    p1 = p_mean + rng.normal(0, np.sqrt(0.25 / n_bits), n) + rng.normal(0, 0.012, n) * (db > 80)
    p1 = np.clip(p1, 0.2, 0.8)
    lag1 = rng.normal(0, 0.02, n) + 0.15 * (0.5 - p1)
    h = -(p1 * np.log2(p1) + (1 - p1) * np.log2(1 - p1))
    t = pd.Timestamp("2026-01-01", tz="UTC") + pd.to_timedelta(np.arange(n) * 0.125, unit="s")
    return pd.DataFrame({
        "window_id": np.arange(1, n + 1),
        "db_value": [f"{x:.1f}" for x in db],
        "window_start_timestamp": t.strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        "n_bits": n_bits,
        "p_one": p1,
        "lag1_corr": lag1,
        "shannon_entropy": h,
    })


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=20000, help="janelas por sessão")
    a = ap.parse_args()
    for name, seed, shift in (("continua1", 1, 0.0), ("continua2", 2, 1.6)):
        d = Path(a.out) / name
        d.mkdir(parents=True, exist_ok=True)
        simulate(a.n, seed, shift).to_csv(d / "janelas_decibelimetro.csv", sep=";", index=False, encoding="utf-8-sig")
        print("escrito", d / "janelas_decibelimetro.csv")


if __name__ == "__main__":
    main()
