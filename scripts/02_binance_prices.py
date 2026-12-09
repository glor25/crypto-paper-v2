"""Langkah 3 — Unduh harga Binance (candle 5 menit) dan periksa kelengkapannya.

Sumber: https://data.binance.vision (data publik resmi Binance), file bulanan:
  data/spot/monthly/klines/<SIMBOL>/5m/<SIMBOL>-5m-<TAHUN>-<BULAN>.zip
Dokumentasi kolom: https://github.com/binance/binance-public-data

Periode penelitian BELUM diputuskan, jadi skrip ini mengunduh rentang LEBAR
(lihat BINANCE_FIRST_MONTH / BINANCE_LAST_MONTH di bawah). Data dipotong nanti,
setelah periode final ditetapkan. Realized variance BELUM dihitung di sini,
karena resolusinya (jam/hari) bergantung pada hasil audit timestamp X.

Yang dilakukan:
  1. Unduh file .zip per bulan + file .CHECKSUM resminya, lalu cocokkan SHA-256
     (memastikan file tidak rusak / tidak berubah). Bulan yang sudah terunduh
     dan cocok dilewati, jadi aman dijalankan ulang.
  2. Gabungkan semua bulan menjadi satu file parquet per simbol.
  3. Periksa per bulan: jumlah candle vs seharusnya (hari x 288), duplikat,
     celah waktu, dan apakah candle pertama tiap bulan jatuh tepat pukul
     00:00 UTC (bukti zona waktu, catatan Revisi 1 T7).

Output:
  data\\raw\\binance\\<SIMBOL>\\*.zip            file asli dari Binance (tidak diubah)
  data\\prices\\<SIMBOL>_5m.parquet               semua candle, kolom open_time_utc dst.
  data\\prices\\cek_kelengkapan_<SIMBOL>.csv      ringkasan per bulan
  logs\\02_binance_prices.log                     catatan unduhan

Cara pakai (PowerShell, di D:\\crypto-paper-v2, venv aktif):
  python scripts\\02_binance_prices.py --symbols BTCUSDT --months 2021-01   # uji coba 1 bulan
  python scripts\\02_binance_prices.py                                      # semua
"""
import argparse
import hashlib
import io
import os
import sys
import time
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402

import pandas as pd  # noqa: E402
import requests  # noqa: E402

BASE_URL = "https://data.binance.vision/data/spot/monthly/klines"
# Rentang lebar: BTCUSDT & ETHUSDT mulai diperdagangkan di Binance Agustus 2017;
# DLT-Tweets berakhir pertengahan 2023.
BINANCE_FIRST_MONTH = "2017-08"
BINANCE_LAST_MONTH = "2023-06"

COLUMNS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
           "quote_volume", "n_trades", "taker_buy_base", "taker_buy_quote", "ignore"]
BARS_PER_DAY = 24 * 12  # 288 candle 5 menit per hari

RAW_DIR = os.path.join(config.DATA_DIR, "raw", "binance")
OUT_DIR = os.path.join(config.DATA_DIR, "prices")
LOG_PATH = os.path.join(config.LOG_DIR, "02_binance_prices.log")


def log(msg):
    print(msg)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(f"{pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M:%S} UTC  {msg}\n")


def month_list(first, last):
    return [p.strftime("%Y-%m") for p in pd.period_range(first, last, freq="M")]


def download_month(session, symbol, interval, month):
    """Unduh satu bulan + checksum. Return (path_zip, status)."""
    name = f"{symbol}-{interval}-{month}.zip"
    folder = os.path.join(RAW_DIR, symbol)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, name)
    url = f"{BASE_URL}/{symbol}/{interval}/{name}"

    r = session.get(url + ".CHECKSUM", timeout=60)
    if r.status_code == 404:
        return None, "tidak_ada_di_binance"
    r.raise_for_status()
    expected = r.text.split()[0].strip().lower()

    if os.path.exists(path) and sha256(path) == expected:
        return path, "sudah_ada_cocok"

    for attempt in range(1, 4):
        r = session.get(url, timeout=300)
        r.raise_for_status()
        if hashlib.sha256(r.content).hexdigest() == expected:
            with open(path, "wb") as f:
                f.write(r.content)
            return path, "diunduh_cocok"
        log(f"  {name}: checksum TIDAK cocok (percobaan {attempt}), unduh ulang ...")
        time.sleep(3)
    raise RuntimeError(f"{name}: checksum tetap tidak cocok setelah 3 percobaan")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_zip(path):
    with zipfile.ZipFile(path) as z:
        csv_name = z.namelist()[0]
        raw = z.read(csv_name)
    df = pd.read_csv(io.BytesIO(raw), header=None)
    # Beberapa file Binance punya baris judul; buang kalau ada
    if not str(df.iloc[0, 0]).strip().isdigit():
        df = df.iloc[1:].reset_index(drop=True)
    df.columns = COLUMNS
    for c in ["open_time", "close_time", "n_trades"]:
        df[c] = pd.to_numeric(df[c]).astype("int64")
    for c in ["open", "high", "low", "close", "volume", "quote_volume", "taker_buy_base", "taker_buy_quote"]:
        df[c] = pd.to_numeric(df[c]).astype("float64")
    return df.drop(columns="ignore")


def to_utc(series):
    """Waktu Unix -> datetime UTC. Binance: milidetik (spot sebelum 2025), mikrodetik (sejak 2025)."""
    unit = "us" if series.max() > 10**14 else "ms"
    return pd.to_datetime(series, unit=unit, utc=True), unit


def check_month(df, month):
    t = df["open_time_utc"]
    start = pd.Timestamp(month + "-01", tz="UTC")
    end = start + pd.offsets.MonthBegin(1)
    expected = int((end - start) / pd.Timedelta(minutes=5))
    in_month = t[(t >= start) & (t < end)]
    gaps = in_month.sort_values().diff().dropna()
    return {
        "bulan": month,
        "candle_ada": int(len(in_month)),
        "candle_seharusnya": expected,
        "candle_hilang": expected - int(in_month.nunique()),
        "duplikat": int(in_month.duplicated().sum()),
        "celah_terpanjang_menit": int(gaps.max() / pd.Timedelta(minutes=1)) if len(gaps) else None,
        "candle_pertama_utc": in_month.min(),
        "mulai_tepat_00_00_utc": bool(len(in_month) and in_month.min() == start),
        "di_luar_bulan": int(len(df) - len(in_month)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="*", default=config.SYMBOLS)
    ap.add_argument("--interval", default=config.KLINE_INTERVAL)
    ap.add_argument("--months", nargs="*", help="bulan tertentu saja, mis. 2021-01 (uji coba)")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(config.LOG_DIR, exist_ok=True)

    months = args.months or month_list(BINANCE_FIRST_MONTH, BINANCE_LAST_MONTH)
    session = requests.Session()
    log(f"Mulai: simbol {args.symbols}, interval {args.interval}, {months[0]} s.d. {months[-1]} ({len(months)} bulan)")

    for symbol in args.symbols:
        frames, checks = [], []
        for i, month in enumerate(months, 1):
            path, status = download_month(session, symbol, args.interval, month)
            if path is None:
                log(f"[{symbol} {i}/{len(months)}] {month}: tidak ada di Binance (dilewati)")
                checks.append({"bulan": month, "status": status})
                continue
            df = read_zip(path)
            df["open_time_utc"], unit = to_utc(df["open_time"])
            df["close_time_utc"], _ = to_utc(df["close_time"])
            c = check_month(df, month)
            c.update(status=status, satuan_waktu=unit, sha256_cocok=True)
            checks.append(c)
            frames.append(df)
            flag = "" if (c["candle_hilang"] == 0 and c["duplikat"] == 0 and c["mulai_tepat_00_00_utc"]) else "  <-- PERIKSA"
            log(f"[{symbol} {i}/{len(months)}] {month}: {status}, {c['candle_ada']:,}/{c['candle_seharusnya']:,} candle, "
                f"hilang {c['candle_hilang']}, mulai {c['candle_pertama_utc']}{flag}")

        if not frames:
            log(f"{symbol}: tidak ada data.")
            continue
        all_df = (pd.concat(frames, ignore_index=True)
                  .drop_duplicates("open_time").sort_values("open_time").reset_index(drop=True))
        all_df.insert(0, "symbol", symbol)
        out = os.path.join(OUT_DIR, f"{symbol}_{args.interval}.parquet")
        all_df.to_parquet(out, index=False)
        chk = pd.DataFrame(checks)
        chk.to_csv(os.path.join(OUT_DIR, f"cek_kelengkapan_{symbol}.csv"), index=False)

        ok = chk.dropna(subset=["candle_ada"]) if "candle_ada" in chk else chk.iloc[0:0]
        log(f"\n{symbol}: {len(all_df):,} candle, {all_df['open_time_utc'].min()} s.d. {all_df['open_time_utc'].max()}")
        if len(ok):
            log(f"  bulan lengkap: {(ok['candle_hilang'] == 0).sum()}/{len(ok)}, "
                f"total candle hilang: {int(ok['candle_hilang'].sum()):,}, "
                f"bulan yang mulai tepat 00:00 UTC: {int(ok['mulai_tepat_00_00_utc'].sum())}/{len(ok)}")
        log(f"  disimpan: {out}\n")


if __name__ == "__main__":
    main()
