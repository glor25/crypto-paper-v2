"""Langkah 6 — Bandingkan ISI tweet antar "sumber" DLT-Tweets (Revisi 1 T3, D1).

Audit timestamp menunjukkan format waktu berganti tajam:
  2021        : 88% ber-UTC (+00:00), 12% tanpa zona
  Jan-Jun 2022: ~78% hanya tanggal, sisanya tanpa zona, ~1 juta tweet/bulan
  Jul-Des 2022: hampir semua tanpa zona, volume turun ~10x
DLT-Tweets tidak punya kolom sumber, jadi "segmen" = periode x format waktu dipakai
sebagai penanda sumber. Skrip ini menghitung apakah ISI tweet tiap segmen berbeda.
Hanya membaca; tidak mengubah atau membuang data apa pun.

Per segmen dihitung:
  jumlah tweet; panjang teks (median, p95); porsi berisi URL, hashtag, cashtag ($btc dll.),
  awalan "RT"; porsi menyebut bitcoin/btc dan ethereum/eth; porsi teks duplikat persis;
  sebaran label sentimen bawaan dan confidence_level.
Plus 30 contoh tweet acak (seed tetap) per segmen untuk dibaca.

Output:
  data\\audit\\banding_sumber.csv        ringkasan per segmen (bisa dibuka di Excel)
  data\\audit\\contoh_per_segmen.csv     30 tweet acak per segmen

Cara pakai (PowerShell, di D:\\crypto-paper-v2, venv aktif):
  python scripts\\04_banding_sumber_x.py
"""
import glob
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RAW = os.path.join(config.DATA_DIR, "raw", "dlt_tweets", "data")
OUT_DIR = os.path.join(config.DATA_DIR, "audit")
SAMPLE_N = 30
SEED = 42
COLS = ["timestamp", "tweet", "sentiment_label", "confidence_level"]

PATTERNS = {
    "url": r"https?://|www\.",
    "hashtag": r"(?<!\w)#\w",
    "cashtag": r"(?<!\w)\$[A-Za-z]{2,6}\b",
    "awalan_RT": r"^\s*RT\b",
    "sebut_btc": r"(?i)\b(?:bitcoin|btc)\b",
    "sebut_eth": r"(?i)\b(?:ethereum|eth)\b",
}


def segment_of(ts):
    """Periode (2021 / 2022H1 / 2022H2) x format waktu. Di luar 2021-2022 -> None."""
    t = ts.fillna("").astype(str).str.strip()
    year = t.str[:4]
    month = pd.to_numeric(t.str[5:7], errors="coerce")
    period = np.where(year == "2021", "2021",
             np.where((year == "2022") & (month <= 6), "2022H1",
             np.where((year == "2022") & (month >= 7), "2022H2", None)))
    has_clock = t.str.contains(r"[T ]\d{2}:\d{2}", regex=True)
    has_tz = has_clock & t.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True)
    fmt = np.where(~has_clock, "tanggal_saja", np.where(has_tz, "dengan_zona", "tanpa_zona"))
    seg = pd.Series(period, index=ts.index).astype(object)
    ok = seg.notna()
    seg[ok] = seg[ok] + " | " + pd.Series(fmt, index=ts.index)[ok]
    return seg


def main():
    files = sorted(glob.glob(os.path.join(RAW, "*.parquet")))
    if not files:
        sys.exit(f"Tidak ada file parquet di {RAW}.")
    import pyarrow.parquet as pq

    os.makedirs(OUT_DIR, exist_ok=True)
    rng = np.random.default_rng(SEED)
    agg = {}          # segmen -> dict penjumlah
    lens = {}         # segmen -> list array panjang teks
    hashes = {}       # segmen -> list array hash teks (untuk duplikat)
    samples = {}      # segmen -> list DataFrame kandidat contoh
    t0 = time.time()

    for i, path in enumerate(files, 1):
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=200_000, columns=COLS):
            df = batch.to_pandas()
            df["segmen"] = segment_of(df["timestamp"])
            df = df[df["segmen"].notna()]
            if df.empty:
                continue
            text = df["tweet"].fillna("").astype(str)
            flags = {k: text.str.contains(p, regex=True) for k, p in PATTERNS.items()}
            for seg, idx in df.groupby("segmen").groups.items():
                a = agg.setdefault(seg, {"jumlah": 0, **{k: 0 for k in PATTERNS},
                                         **{f"label_{x}": 0 for x in ("bullish", "bearish", "neutral")},
                                         **{f"conf_{x}": 0 for x in ("low", "medium", "high")}})
                a["jumlah"] += len(idx)
                for k in PATTERNS:
                    a[k] += int(flags[k].loc[idx].sum())
                for lab, c in df.loc[idx, "sentiment_label"].value_counts().items():
                    if f"label_{lab}" in a:
                        a[f"label_{lab}"] += int(c)
                for lab, c in df.loc[idx, "confidence_level"].value_counts().items():
                    if f"conf_{lab}" in a:
                        a[f"conf_{lab}"] += int(c)
                lens.setdefault(seg, []).append(text.loc[idx].str.len().to_numpy(np.int32))
                hashes.setdefault(seg, []).append(
                    pd.util.hash_pandas_object(text.loc[idx], index=False).to_numpy())
                take = min(len(idx), 5)
                pick = rng.choice(np.asarray(idx), size=take, replace=False)
                samples.setdefault(seg, []).append(df.loc[pick, ["segmen", "timestamp", "tweet",
                                                                  "sentiment_label", "confidence_level"]])
        print(f"[{i}/{len(files)}] {os.path.basename(path)} selesai ({time.time() - t0:.0f} dtk)", flush=True)

    rows = []
    for seg in sorted(agg):
        a = agg[seg]
        n = a["jumlah"]
        L = np.concatenate(lens[seg])
        H = np.concatenate(hashes[seg])
        n_unique = len(np.unique(H))
        row = {"segmen": seg, "jumlah": n,
               "panjang_median": int(np.median(L)), "panjang_p95": int(np.percentile(L, 95)),
               "persen_duplikat": round(100 * (1 - n_unique / n), 1)}
        for k in PATTERNS:
            row[f"persen_{k}"] = round(100 * a[k] / n, 1)
        for x in ("bullish", "bearish", "neutral"):
            row[f"persen_label_{x}"] = round(100 * a[f"label_{x}"] / n, 1)
        for x in ("low", "medium", "high"):
            row[f"persen_conf_{x}"] = round(100 * a[f"conf_{x}"] / n, 1)
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(OUT_DIR, "banding_sumber.csv"), index=False, encoding="utf-8-sig")

    smp = []
    for seg, parts in samples.items():
        allc = pd.concat(parts, ignore_index=True)
        smp.append(allc.sample(n=min(SAMPLE_N, len(allc)), random_state=SEED))
    pd.concat(smp, ignore_index=True).sort_values("segmen").to_csv(
        os.path.join(OUT_DIR, "contoh_per_segmen.csv"), index=False, encoding="utf-8-sig")

    pd.set_option("display.width", 250, "display.max_columns", 30)
    show = out.set_index("segmen").T
    print("\nPerbandingan per segmen (persen kecuali jumlah & panjang):")
    print(show.to_string())
    print(f"\nDisimpan: {OUT_DIR}\\banding_sumber.csv dan contoh_per_segmen.csv  ({time.time() - t0:.0f} dtk)")


if __name__ == "__main__":
    main()
