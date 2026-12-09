"""Langkah 3 — Audit timestamp DLT-Tweets (menjawab review T1, T3, T4, T6, D1, D2).

Dijalankan SEBELUM filter. Tidak membuang apa pun; hanya menghitung.

Untuk setiap bulan (semua tahun yang ada di dataset) dihitung:
  total, kosong, tanggal_saja, tanpa_zona, dengan_zona,
  zona_utc (+00:00 / Z), zona_non_utc (offset lain),
  tengah_malam (jam 00:00:00), detik_nol, menit_detik_nol,
  dan berapa yang mengandung kata kunci crypto (config.CRYPTO_KEYWORDS).

Output (folder data/audit/):
  ts_format_per_bulan.csv      -> tabel utama untuk paper (porsi format per bulan)
  ts_offset_counts.csv         -> offset zona waktu apa saja yang muncul
  ts_menit_per_bulan.csv       -> sebaran menit (0-59) per bulan, untuk deteksi pembulatan
  ts_detik_per_bulan.csv       -> sebaran detik (0-59) per bulan
  ts_jam_per_format.csv        -> profil jam-dalam-sehari per format (dengan_zona vs tanpa_zona)

Membaca file LOKAL hasil Langkah 1 di data\\raw\\dlt_tweets\\data\\ (tidak menghubungi
Hugging Face). Jalankan setelah 00_inspect_dataset.py.
Cara pakai (PowerShell, di D:\\crypto-paper-v2, venv aktif):
  python scripts\\01_audit_timestamp.py --max-files 1   # uji coba
  python scripts\\01_audit_timestamp.py                 # semua file
"""
import argparse
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import CRYPTO_KEYWORDS, DATA_DIR, X_REPO  # noqa: E402  (mengatur HF_HOME)

import pandas as pd  # noqa: E402

OUT_DIR = os.path.join(DATA_DIR, "audit")
TEXT_COLS = ["text", "content", "tweet"]
TIME_COLS = ["datetime", "timestamp", "created_at", "date"]

DATE_RE = r"^(\d{4})-(\d{2})-(\d{2})"
CLOCK_RE = r"[T ](\d{2}):(\d{2})(?::(\d{2}))?"
TZ_RE = r"(Z|[+-]\d{2}:?\d{2})$"


def keyword_pattern(keywords):
    parts = [re.escape(k.lower()) for k in keywords]
    return r"(?<![A-Za-z0-9_])(?:" + "|".join(parts) + r")(?![A-Za-z0-9_])"


def find_col(columns, candidates):
    for c in candidates:
        if c in columns:
            return c
    return None


def audit_batch(t, x, kw_pat):
    """t, x: pandas Series (teks). Return DataFrame per baris dengan kolom ringkas."""
    t = t.fillna("").astype(str).str.strip()
    d = t.str.extract(DATE_RE)
    c = t.str.extract(CLOCK_RE)
    z = t.str.extract(TZ_RE)[0]

    month = (d[0] + "-" + d[1]).fillna("tidak_terbaca")
    has_clock = c[0].notna()
    has_tz = z.notna() & has_clock
    tz_norm = z.str.replace(":", "", regex=False).replace({"Z": "+0000"})

    fmt = pd.Series("tanpa_zona", index=t.index)
    fmt[~has_clock] = "tanggal_saja"
    fmt[has_tz] = "dengan_zona"
    fmt[t == ""] = "kosong"

    hh = pd.to_numeric(c[0], errors="coerce")
    mm = pd.to_numeric(c[1], errors="coerce")
    ss = pd.to_numeric(c[2], errors="coerce").fillna(0)

    return pd.DataFrame({
        "bulan": month,
        "format": fmt,
        "offset": tz_norm.where(has_tz, ""),
        "jam": hh,
        "menit": mm,
        "detik": ss,
        "kata_kunci": x.fillna("").astype(str).str.contains(kw_pat, case=False, regex=True),
    })


def main():
    import pyarrow.parquet as pq
    import glob

    ap = argparse.ArgumentParser()
    ap.add_argument("--max-files", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=300_000)
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    kw_pat = keyword_pattern(CRYPTO_KEYWORDS)
    raw = os.path.join(DATA_DIR, "raw", "dlt_tweets", "data")   # hasil Langkah 1 (unduhan)
    files = sorted(glob.glob(os.path.join(raw, "*.parquet")))
    if not files:
        sys.exit(f"Tidak ada file parquet di {raw}. Jalankan Langkah 1 (unduh) dulu.")
    if args.max_files:
        files = files[: args.max_files]
    print(f"{X_REPO} (file lokal): {len(files)} file parquet akan diaudit.\n", flush=True)

    fmt_parts, off_parts, min_parts, sec_parts, hour_parts = [], [], [], [], []
    t_start = time.time()
    n_total = 0
    for i, local in enumerate(files, 1):
        fname = os.path.basename(local)
        pf = pq.ParquetFile(local)
        cols = pf.schema_arrow.names
        tcol, xcol = find_col(cols, TIME_COLS), find_col(cols, TEXT_COLS)
        if i == 1:
            print(f"Kolom: {cols}")
            print(f"Kolom waktu: '{tcol}' (tipe {pf.schema_arrow.field(tcol).type}), kolom teks: '{xcol}'\n")
        n_file = 0
        for batch in pf.iter_batches(batch_size=args.batch_size, columns=[tcol, xcol]):
            df = batch.to_pandas()
            a = audit_batch(df[tcol], df[xcol], kw_pat)
            n_file += len(a)

            a["tengah_malam"] = (a["jam"] == 0) & (a["menit"] == 0) & (a["detik"] == 0)
            a["detik_nol"] = a["detik"].eq(0) & a["jam"].notna()
            a["menit_detik_nol"] = a["detik_nol"] & a["menit"].eq(0)
            a["zona_utc"] = a["offset"].eq("+0000")
            a["zona_non_utc"] = a["offset"].ne("") & ~a["zona_utc"]

            g = a.groupby("bulan")
            f = pd.crosstab(a["bulan"], a["format"])
            f["total"] = g.size()
            for col in ["tengah_malam", "detik_nol", "menit_detik_nol", "zona_utc", "zona_non_utc", "kata_kunci"]:
                f[col] = g[col].sum()
            fmt_parts.append(f)

            off_parts.append(a.loc[a["offset"] != "", "offset"].value_counts())
            timed = a[a["jam"].notna()]
            min_parts.append(pd.crosstab(timed["bulan"], timed["menit"].astype(int)))
            sec_parts.append(pd.crosstab(timed["bulan"], timed["detik"].astype(int)))
            hour_parts.append(pd.crosstab(timed["format"], timed["jam"].astype(int)))
            print(f"  [{i}/{len(files)}] {fname}: {n_file:,} baris", end="\r", flush=True)
        n_total += n_file
        print(f"  [{i}/{len(files)}] {fname}: {n_file:,} baris selesai ({time.time() - t_start:.0f} dtk)", flush=True)

    def combine(parts):
        return pd.concat(parts).groupby(level=0).sum().fillna(0).astype("int64")

    fmt = combine(fmt_parts)
    order = ["total", "kosong", "tanggal_saja", "tanpa_zona", "dengan_zona", "zona_utc", "zona_non_utc",
             "tengah_malam", "detik_nol", "menit_detik_nol", "kata_kunci"]
    for col in order:
        if col not in fmt:
            fmt[col] = 0
    fmt = fmt[order].sort_index()
    fmt.to_csv(os.path.join(OUT_DIR, "ts_format_per_bulan.csv"))

    offs = pd.concat(off_parts).groupby(level=0).sum().sort_values(ascending=False) if off_parts else pd.Series(dtype=int)
    offs.rename("jumlah").to_csv(os.path.join(OUT_DIR, "ts_offset_counts.csv"))
    combine(min_parts).sort_index().to_csv(os.path.join(OUT_DIR, "ts_menit_per_bulan.csv"))
    combine(sec_parts).sort_index().to_csv(os.path.join(OUT_DIR, "ts_detik_per_bulan.csv"))
    combine(hour_parts).to_csv(os.path.join(OUT_DIR, "ts_jam_per_format.csv"))

    # Ringkasan per tahun untuk dibaca di terminal
    yr = fmt.copy()
    yr.index = yr.index.str[:4]
    yr = yr.groupby(level=0).sum()
    pct = yr[["tanggal_saja", "tanpa_zona", "dengan_zona", "zona_non_utc", "tengah_malam"]].div(yr["total"], axis=0)
    print(f"\nTotal baris: {n_total:,}\n")
    print("Jumlah per tahun:")
    print(yr[["total", "tanggal_saja", "tanpa_zona", "dengan_zona", "zona_non_utc", "tengah_malam", "kata_kunci"]].to_string())
    print("\nPorsi per tahun:")
    print((pct * 100).round(1).astype(str).add("%").to_string())
    print("\nOffset zona waktu teratas:")
    print(offs.head(10).to_string())
    print(f"\nSemua tabel disimpan di {OUT_DIR}\\")


if __name__ == "__main__":
    main()
