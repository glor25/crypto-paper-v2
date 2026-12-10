"""Langkah 8 — Cleaning data Telegram (8 channel) untuk desain B (harian, 2021-2022).

Membaca data mentah di data\\raw\\telegram\\<channel>.csv (TIDAK diubah). Hasil ditulis terpisah.
Waktu pesan = UTC (sudah dibuktikan dengan cek_utc_telegram.py).

Aturan (disetujui 10 Des 2026), dicatat jumlah yang dibuang PER CHANNEL PER BULAN:
  1. tanpa_teks          pesan tanpa teks (hanya media, atau pesan layanan)
  2. kurang_3_kata       < 3 kata huruf (>= 2 huruf), URL tidak dihitung
  3. non_latin           < 50% huruf adalah huruf Latin
  4. duplikat_hari_sama  teks ternormalisasi sama, di channel dan tanggal yang sama (simpan satu)
                         KECUALI kelompok on-chain (whale_alert_io, glassnode): teks yang sama
                         bisa berarti transaksi/kejadian berbeda, jadi tidak dibuang.
Tidak ada aturan spam (penulis = lembaga) dan tidak ada saringan kata kunci (channel khusus crypto);
sebut_btc / sebut_eth hanya ditandai.

Kolom tambahan: tanggal_utc, kelompok, channel_tetap (6 channel aktif sejak sebelum Des 2020),
  teks_norm (huruf kecil, URL -> [URL]), sebut_btc, sebut_eth.

Output:
  data\\clean\\telegram.parquet                pesan bersih semua channel
  data\\clean\\telegram_log_per_bulan.csv      per channel per bulan: dipindai, dibuang tiap aturan, disimpan
  data\\clean\\telegram_ringkasan.csv          per channel: total tiap aturan + per tahun
  logs\\06_clean_telegram.log

Cara pakai (PowerShell, di D:\\crypto-paper-v2, venv aktif):
  python scripts\\06_clean_telegram.py
"""
import glob
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RAW = os.path.join(config.DATA_DIR, "raw", "telegram")
CLEAN_DIR = os.path.join(config.DATA_DIR, "clean")
LOG_PATH = os.path.join(config.LOG_DIR, "06_clean_telegram.log")

PERIOD_START, PERIOD_END = "2020-12-01", "2022-12-31"
MIN_WORDS = 3
MIN_LATIN_SHARE = 0.5
NO_DEDUP_GROUPS = {"onchain"}
# 6 channel yang aktif sejak sebelum awal periode (hasil --check 9 Des 2026)
FIXED_CHANNELS = {"cointelegraph", "unfolded", "whale_alert_io", "glassnode",
                  "binance_announcements", "Bybit_Announcements"}
STEPS = ["tanpa_teks", "kurang_3_kata", "non_latin", "duplikat_hari_sama"]
URL_RE = r"https?://\S+|www\.\S+|t\.me/\S+"


def log(msg):
    print(msg, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(f"{pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M:%S} UTC  {msg}\n")


def main():
    os.makedirs(CLEAN_DIR, exist_ok=True)
    os.makedirs(config.LOG_DIR, exist_ok=True)
    t0 = time.time()
    files = sorted(f for f in glob.glob(os.path.join(RAW, "*.csv"))
                   if os.path.basename(f)[:-4] in config.TELEGRAM_GROUPS)
    if not files:
        sys.exit(f"Tidak ada file channel di {RAW}. Jalankan 03_scrape_telegram.py dulu.")
    log(f"Cleaning Telegram: {len(files)} channel, periode {PERIOD_START} s.d. {PERIOD_END}")

    df = pd.concat([pd.read_csv(f, dtype=str, keep_default_na=False, encoding="utf-8") for f in files],
                   ignore_index=True)
    df["tanggal_utc"] = pd.to_datetime(df["date_utc"], utc=True).dt.strftime("%Y-%m-%d")
    df = df[(df["tanggal_utc"] >= PERIOD_START) & (df["tanggal_utc"] <= PERIOD_END)].copy()
    df["bulan"] = df["tanggal_utc"].str[:7]
    df["kelompok"] = df["channel"].map(config.TELEGRAM_GROUPS)

    text = df["text"].fillna("")
    no_url = text.str.replace(URL_RE, " ", regex=True)
    n_words = no_url.str.count(r"[A-Za-z]{2,}")
    letters = no_url.str.count(r"[^\W\d_]")
    latin = no_url.str.count(r"[A-Za-z]")
    latin_share = (latin / letters.where(letters > 0)).fillna(0)
    df["teks_norm"] = (text.str.lower().str.replace(URL_RE, "[URL]", regex=True)
                       .str.replace(r"\s+", " ", regex=True).str.strip())

    alive = pd.Series(True, index=df.index)
    drop = {}
    m = text.str.strip() == ""
    drop["tanpa_teks"] = m & alive; alive &= ~m
    m = n_words < MIN_WORDS
    drop["kurang_3_kata"] = m & alive; alive &= ~m
    m = latin_share < MIN_LATIN_SHARE
    drop["non_latin"] = m & alive; alive &= ~m
    # duplikat: hanya di antara pesan yang masih hidup, urut waktu, kecuali kelompok on-chain
    order = df.assign(_alive=alive).sort_values(["channel", "date_utc", "msg_id"])
    cand = order[order["_alive"] & ~order["kelompok"].isin(NO_DEDUP_GROUPS)]
    dup_idx = cand.index[cand.duplicated(subset=["channel", "tanggal_utc", "teks_norm"])]
    m = pd.Series(False, index=df.index)
    m.loc[dup_idx] = True
    drop["duplikat_hari_sama"] = m & alive; alive &= ~m

    # catatan per channel per bulan
    rec = pd.DataFrame({"dipindai": 1, **{k: v.astype(int) for k, v in drop.items()}}, index=df.index)
    logm = rec.groupby([df["channel"], df["bulan"]]).sum()
    logm["disimpan"] = logm["dipindai"] - logm[STEPS].sum(axis=1)
    logm.to_csv(os.path.join(CLEAN_DIR, "telegram_log_per_bulan.csv"), encoding="utf-8-sig")

    out = df[alive].copy()
    out["channel_tetap"] = out["channel"].isin(FIXED_CHANNELS)
    out["sebut_btc"] = out["text"].str.contains(r"(?i)(?<![A-Za-z0-9_])[$#]?(?:bitcoin|btc)(?![A-Za-z0-9_])", regex=True)
    out["sebut_eth"] = out["text"].str.contains(r"(?i)(?<![A-Za-z0-9_])[$#]?(?:ethereum|eth)(?![A-Za-z0-9_])", regex=True)
    for c in ("views", "forwards", "replies"):
        out[c] = pd.to_numeric(out[c], errors="coerce")
    for c in ("has_media", "is_forward"):
        out[c] = out[c].str.lower() == "true"
    out["msg_id"] = pd.to_numeric(out["msg_id"], errors="coerce").astype("Int64")
    cols = ["channel", "kelompok", "channel_tetap", "msg_id", "date_utc", "tanggal_utc", "text", "teks_norm",
            "sebut_btc", "sebut_eth", "views", "forwards", "replies", "has_media", "media_type",
            "is_forward", "fwd_from_id", "edit_date_utc", "grouped_id"]
    out = out[cols].sort_values(["date_utc", "channel", "msg_id"]).reset_index(drop=True)
    out.to_parquet(os.path.join(CLEAN_DIR, "telegram.parquet"), index=False, compression="zstd")

    per_ch = logm.groupby(level=0).sum()
    per_year = pd.crosstab(out["channel"], out["tanggal_utc"].str[:4])
    ring = per_ch.join(per_year).fillna(0).astype("int64")
    ring.loc["TOTAL"] = ring.sum()
    ring.insert(0, "kelompok", [config.TELEGRAM_GROUPS.get(c, "") for c in ring.index])
    ring.insert(1, "channel_tetap", ["" if c == "TOTAL" else c in FIXED_CHANNELS for c in ring.index])
    ring.to_csv(os.path.join(CLEAN_DIR, "telegram_ringkasan.csv"), encoding="utf-8-sig")

    tot = ring.loc["TOTAL"]
    assert int(tot["dipindai"]) - int(sum(tot[s] for s in STEPS)) == int(tot["disimpan"]) == len(out), \
        "Jumlah tidak cocok! Laporkan ke Claude."

    pd.set_option("display.width", 220, "display.max_columns", 20)
    log("\nRINGKASAN per channel:")
    log(ring.to_string())
    pct = {s: f"{100 * tot[s] / tot['dipindai']:.2f}%" for s in STEPS + ["disimpan"]}
    log(f"\nTotal: dipindai {int(tot['dipindai']):,} | " + " | ".join(f"{s} {int(tot[s]):,} ({pct[s]})" for s in STEPS)
        + f" | disimpan {int(tot['disimpan']):,} ({pct['disimpan']})")
    log(f"Cek: dipindai - semua yang dibuang = disimpan -> cocok. ({time.time() - t0:.0f} dtk)")
    log(f"Hasil: {os.path.join(CLEAN_DIR, 'telegram.parquet')}")


if __name__ == "__main__":
    main()
