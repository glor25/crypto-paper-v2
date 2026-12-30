"""Langkah 8b — Cleaning tambahan Telegram dari temuan EDA lanjutan (disetujui 30 Des 2026).

Membaca data\\clean\\telegram.parquet (hasil 06_clean_telegram.py, TIDAK diubah). Hasil ditulis terpisah,
sehingga uji "dengan vs tanpa" langkah ini tetap bisa dilakukan.

Aturan:
  1. tanda_tangan    Tanda tangan channel dihapus dari teks untuk LLM/model (kolom baru teks_model).
                     Kolom text asli TIDAK diubah, dan pesan TIDAK dibuang karena aturan ini.
                       - wublockchainenglish: mulai "— Wu Blockchain (@WuBlockchain)" sampai akhir pesan
                         (tanggal tweet asli, stempel waktu IFTTT, "via Twitter ...")
                       - watcherguru: baris yang isinya hanya "@WatcherGuru" atau "📰 Full Story"
  2. jadi_pendek     Pesan yang setelah tanda tangan dihapus tinggal < 3 kata huruf (URL tidak dihitung)
                     dibuang, mengikuti aturan kurang_3_kata di langkah 8.
  3. lonjakan_whale  whale_alert_io: pesan dengan teks_norm yang sama, muncul <= 10 menit setelah pesan
                     identik sebelumnya, dibuang (pesan pertama di setiap lonjakan disimpan).
                     Duplikat on-chain yang berjarak > 10 menit tetap dipertahankan (aturan 10 Des).

Output:
  data\\clean\\telegram_v2.parquet               pesan bersih + kolom teks_model, tanda_tangan_dihapus
  data\\clean\\telegram_v2_log_per_bulan.csv     per channel per bulan: dipindai, dibuang tiap aturan, disimpan
  data\\clean\\telegram_v2_ringkasan.csv         per channel: total tiap aturan + per tahun
  data\\clean\\telegram_v2_dibuang.csv           daftar semua pesan yang dibuang (untuk dicek manual)
  logs\\06b_clean_telegram_tambahan.log

Cara pakai (PowerShell, di D:\\crypto-paper-v2, venv aktif):
  python scripts\\06b_clean_telegram_tambahan.py
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402

import pandas as pd  # noqa: E402

CLEAN_DIR = os.path.join(config.DATA_DIR, "clean")
IN_PATH = os.path.join(CLEAN_DIR, "telegram.parquet")

MIN_WORDS = 3                      # sama dengan langkah 8
WHALE_CHANNEL = "whale_alert_io"
WHALE_GAP = pd.Timedelta(minutes=10)
STEPS = ["jadi_pendek", "lonjakan_whale"]
URL_RE = r"https?://\S+|www\.\S+|t\.me/\S+"   # sama dengan langkah 8

# Pola tanda tangan per channel (hasil pemeriksaan data 30 Des 2026)
WU_SIG = r"\s*—\s*Wu Blockchain\s*\(@WuBlockchain\)[\s\S]*$"
WG_SIG = r"(?im)^[ \t]*(?:📰[ \t]*Full Story|@WatcherGuru)[ \t]*$"


def log(msg, path):
    print(msg, flush=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"{pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M:%S} UTC  {msg}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=CLEAN_DIR, help="folder hasil (bawaan: data\\clean)")
    ap.add_argument("--log-dir", default=config.LOG_DIR)
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)
    log_path = os.path.join(args.log_dir, "06b_clean_telegram_tambahan.log")
    t0 = time.time()

    df = pd.read_parquet(IN_PATH)
    log(f"Cleaning tambahan Telegram: {len(df):,} pesan dari {IN_PATH}", log_path)
    df["bulan"] = df["tanggal_utc"].str[:7]

    # --- Aturan 1: tanda tangan channel -> kolom teks_model ---
    def rapikan(s):  # baris kosong berlebih dan spasi di ujung; dipakai untuk semua channel
        return s.str.replace(r"\n{3,}", "\n\n", regex=True).str.strip()

    asli = rapikan(df["text"])
    teks = df["text"].copy()
    wu = df["channel"].eq("wublockchainenglish")
    wg = df["channel"].eq("watcherguru")
    teks[wu] = teks[wu].str.replace(WU_SIG, "", regex=True)
    teks[wg] = teks[wg].str.replace(WG_SIG, "", regex=True)
    df["teks_model"] = rapikan(teks)
    df["tanda_tangan_dihapus"] = df["teks_model"] != asli

    alive = pd.Series(True, index=df.index)
    drop = {}

    # --- Aturan 2: jadi terlalu pendek setelah tanda tangan dihapus ---
    n_words = df["teks_model"].str.replace(URL_RE, " ", regex=True).str.count(r"[A-Za-z]{2,}")
    m = df["tanda_tangan_dihapus"] & (n_words < MIN_WORDS)
    drop["jadi_pendek"] = m & alive; alive &= ~m

    # --- Aturan 3: lonjakan Whale Alert identik <= 10 menit ---
    ts = pd.to_datetime(df["date_utc"], utc=True)
    w = df[alive & df["channel"].eq(WHALE_CHANNEL)].assign(_ts=ts).sort_values(["teks_norm", "_ts", "msg_id"])
    gap = w.groupby("teks_norm")["_ts"].diff()
    m = pd.Series(False, index=df.index)
    m.loc[w.index[gap.le(WHALE_GAP).to_numpy()]] = True
    drop["lonjakan_whale"] = m & alive; alive &= ~m

    # --- Catatan per channel per bulan ---
    rec = pd.DataFrame({"dipindai": 1, "tanda_tangan_dihapus": df["tanda_tangan_dihapus"].astype(int),
                        **{k: v.astype(int) for k, v in drop.items()}}, index=df.index)
    logm = rec.groupby([df["channel"], df["bulan"]]).sum()
    logm["disimpan"] = logm["dipindai"] - logm[STEPS].sum(axis=1)
    logm.to_csv(os.path.join(args.out_dir, "telegram_v2_log_per_bulan.csv"), encoding="utf-8-sig")

    alasan = pd.Series("", index=df.index)
    for k, v in drop.items():
        alasan[v] = k
    gone = df[~alive].assign(alasan=alasan[~alive])
    gone[["alasan", "channel", "msg_id", "date_utc", "text", "teks_model"]].sort_values(
        ["alasan", "channel", "date_utc"]).to_csv(
        os.path.join(args.out_dir, "telegram_v2_dibuang.csv"), index=False, encoding="utf-8-sig")

    out = df[alive].drop(columns=["bulan"]).sort_values(["date_utc", "channel", "msg_id"]).reset_index(drop=True)
    out.to_parquet(os.path.join(args.out_dir, "telegram_v2.parquet"), index=False, compression="zstd")

    per_ch = logm.groupby(level=0).sum()
    per_year = pd.crosstab(out["channel"], out["tanggal_utc"].str[:4])
    ring = per_ch.join(per_year).fillna(0).astype("int64")
    ring.loc["TOTAL"] = ring.sum()
    ring.insert(0, "kelompok", [config.TELEGRAM_GROUPS.get(c, "") for c in ring.index])
    ring.to_csv(os.path.join(args.out_dir, "telegram_v2_ringkasan.csv"), encoding="utf-8-sig")

    tot = ring.loc["TOTAL"]
    assert int(tot["dipindai"]) - int(sum(tot[s] for s in STEPS)) == int(tot["disimpan"]) == len(out), \
        "Jumlah tidak cocok! Laporkan ke Claude."

    pd.set_option("display.width", 220, "display.max_columns", 20)
    log("\nRINGKASAN per channel:", log_path)
    log(ring.to_string(), log_path)
    log(f"\nTanda tangan dihapus dari teks_model: {int(tot['tanda_tangan_dihapus']):,} pesan (tidak dibuang)", log_path)
    log(f"Total: dipindai {int(tot['dipindai']):,} | " + " | ".join(f"{s} {int(tot[s]):,}" for s in STEPS)
        + f" | disimpan {int(tot['disimpan']):,}", log_path)
    log(f"Cek: dipindai - semua yang dibuang = disimpan -> cocok. ({time.time() - t0:.0f} dtk)", log_path)
    log(f"Hasil: {os.path.join(args.out_dir, 'telegram_v2.parquet')}", log_path)


if __name__ == "__main__":
    main()