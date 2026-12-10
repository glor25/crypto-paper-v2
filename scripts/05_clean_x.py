"""Langkah 7 — Cleaning data X (DLT-Tweets) untuk desain B (harian, 2021-2022).

Membaca data mentah di data\\raw\\dlt_tweets\\data\\ (TIDAK diubah). Hasil ditulis terpisah.

Aturan (disetujui 9 Des 2026), dicatat jumlah yang dibuang PER BULAN:
  1. di_luar_periode     tanggal di luar 2020-12-01 s.d. 2022-12-31, atau tanggal tidak terbaca
  2. tanpa_kata_kunci    tidak menyebut kata kunci crypto (config.CRYPTO_KEYWORDS)
  3. kurang_3_kata       < 3 kata huruf (>= 2 huruf), URL tidak dihitung
  4. non_latin           < 50% huruf adalah huruf Latin
  5. spam                teks ternormalisasi yang sama muncul >= 50 kali (semua salinan dibuang)
  6. duplikat_hari_sama  teks ternormalisasi yang sama di tanggal yang sama (simpan satu)
Tanggal: tweet ber-UTC -> tanggal UTC; tanpa zona & hanya tanggal -> tanggal seperti tertulis.
Jam 00:00:00 palsu tetap dipakai (tanggalnya benar) tetapi ditandai.

Normalisasi (untuk aturan 5 dan 6 saja; teks asli tetap disimpan):
  huruf kecil, URL -> [URL], spasi berlebih dirapikan.

Kolom tambahan: tanggal_utc, format_waktu, jam_00_palsu, sumber_perkiraan
  (K1_hashtag = segmen tanpa_zona; K2 = 2021 dengan_zona & Jan-Jun 2022 tanggal_saja;
   lainnya = sisanya), sebut_btc, sebut_eth, label/skor/confidence bawaan dataset.

Dua tahap:
  Tahap 1: aturan 1-4 per file -> data\\interim\\x_tahap1\\ (bisa dihapus setelah selesai,
           dengan izin pengguna)
  Tahap 2: hitung spam & duplikat secara global -> data\\clean\\x\\

Output:
  data\\clean\\x\\part-00..13.parquet           tweet bersih
  data\\clean\\x_log_per_bulan.csv              jumlah per bulan sebelum/sesudah tiap aturan
  data\\clean\\x_spam_dibuang.csv               teks spam (>= 50 salinan) untuk diperiksa manual
  data\\clean\\x_ringkasan.csv                  total per aturan + per sumber_perkiraan
  logs\\05_clean_x.log

Cara pakai (PowerShell, di D:\\crypto-paper-v2, venv aktif):
  python scripts\\05_clean_x.py --max-files 1    # uji coba (spam/duplikat hanya dalam 1 file)
  python scripts\\05_clean_x.py                  # semua 14 file
"""
import argparse
import glob
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RAW = os.path.join(config.DATA_DIR, "raw", "dlt_tweets", "data")
INTERIM = os.path.join(config.DATA_DIR, "interim", "x_tahap1")
CLEAN_DIR = os.path.join(config.DATA_DIR, "clean")
OUT_X = os.path.join(CLEAN_DIR, "x")
LOG_PATH = os.path.join(config.LOG_DIR, "05_clean_x.log")

PERIOD_START, PERIOD_END = "2020-12-01", "2022-12-31"
MIN_WORDS = 3
MIN_LATIN_SHARE = 0.5
SPAM_MIN_COPIES = 50
COLS = ["timestamp", "tweet", "sentiment_label", "sentiment_score", "confidence_level"]
STEPS = ["di_luar_periode", "tanpa_kata_kunci", "kurang_3_kata", "non_latin", "spam", "duplikat_hari_sama"]

URL_RE = r"https?://\S+|www\.\S+"


def log(msg):
    print(msg, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(f"{pd.Timestamp.now('UTC'):%Y-%m-%d %H:%M:%S} UTC  {msg}\n")


def keyword_pattern(keywords):
    parts = [re.escape(k.lower()) for k in keywords]
    return r"(?<![A-Za-z0-9_])(?:" + "|".join(parts) + r")(?![A-Za-z0-9_])"


def stage1_batch(df, kw_pat):
    """Aturan 1-4. Return (DataFrame lolos, Series bulan per baris asli, dict mask buang)."""
    t = df["timestamp"].fillna("").astype(str).str.strip()
    has_clock = t.str.contains(r"[T ]\d{2}:\d{2}", regex=True)
    has_tz = has_clock & t.str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True)
    fmt = pd.Series(np.where(~has_clock, "tanggal_saja", np.where(has_tz, "dengan_zona", "tanpa_zona")),
                    index=df.index)

    # tanggal: ber-UTC -> konversi ke UTC; lainnya -> 10 karakter pertama seperti tertulis
    tanggal = t.str[:10]
    if has_tz.any():
        utc = pd.to_datetime(t[has_tz], utc=True, format="mixed", errors="coerce")
        tanggal.loc[has_tz] = utc.dt.strftime("%Y-%m-%d")
    valid = pd.to_datetime(tanggal, format="%Y-%m-%d", errors="coerce").notna()
    bulan = tanggal.str[:7].where(valid, "tidak_terbaca")

    text = df["tweet"].fillna("").astype(str)
    no_url = text.str.replace(URL_RE, " ", regex=True)
    n_words = no_url.str.count(r"[A-Za-z]{2,}")
    letters = no_url.str.count(r"[^\W\d_]")
    latin = no_url.str.count(r"[A-Za-z]")
    latin_share = (latin / letters.where(letters > 0)).fillna(0)

    drop = {}
    alive = pd.Series(True, index=df.index)
    m = ~valid | (tanggal < PERIOD_START) | (tanggal > PERIOD_END)
    drop["di_luar_periode"] = m & alive; alive &= ~m
    m = ~text.str.contains(kw_pat, case=False, regex=True)
    drop["tanpa_kata_kunci"] = m & alive; alive &= ~m
    m = n_words < MIN_WORDS
    drop["kurang_3_kata"] = m & alive; alive &= ~m
    m = latin_share < MIN_LATIN_SHARE
    drop["non_latin"] = m & alive; alive &= ~m

    k = df[alive]
    year, month = tanggal[alive].str[:4], pd.to_numeric(tanggal[alive].str[5:7], errors="coerce")
    f = fmt[alive]
    sumber = np.where(f == "tanpa_zona", "K1_hashtag",
             np.where(((year == "2021") & (f == "dengan_zona")) |
                      ((year == "2022") & (month <= 6) & (f == "tanggal_saja")), "K2", "lainnya"))
    norm = (text[alive].str.lower().str.replace(URL_RE, "[URL]", regex=True)
            .str.replace(r"\s+", " ", regex=True).str.strip())
    out = pd.DataFrame({
        "tanggal_utc": tanggal[alive].to_numpy(),
        "timestamp_asli": t[alive].to_numpy(),
        "format_waktu": f.to_numpy(),
        "jam_00_palsu": ((f != "tanggal_saja") & t[alive].str.contains(r"[T ]00:00:00", regex=True)).to_numpy(),
        "sumber_perkiraan": sumber,
        "tweet": text[alive].to_numpy(),
        "tweet_norm": norm.to_numpy(),
        "sebut_btc": text[alive].str.contains(r"(?i)(?<![A-Za-z0-9_])(?:\$|#)?(?:bitcoin|btc)(?![A-Za-z0-9_])", regex=True).to_numpy(),
        "sebut_eth": text[alive].str.contains(r"(?i)(?<![A-Za-z0-9_])(?:\$|#)?(?:ethereum|eth)(?![A-Za-z0-9_])", regex=True).to_numpy(),
        "label_bawaan": k["sentiment_label"].to_numpy(),
        "skor_bawaan": k["sentiment_score"].to_numpy(),
        "conf_bawaan": k["confidence_level"].to_numpy(),
    })
    out["h"] = pd.util.hash_pandas_object(out["tweet_norm"], index=False).to_numpy()
    return out, bulan, drop


def main():
    import pyarrow as pa
    import pyarrow.parquet as pq

    ap = argparse.ArgumentParser()
    ap.add_argument("--max-files", type=int, default=0, help="proses N file pertama saja (uji coba)")
    ap.add_argument("--batch-size", type=int, default=100_000)
    args = ap.parse_args()
    for d in (INTERIM, OUT_X, config.LOG_DIR):
        os.makedirs(d, exist_ok=True)

    files = sorted(glob.glob(os.path.join(RAW, "*.parquet")))
    if not files:
        sys.exit(f"Tidak ada file parquet di {RAW}.")
    if args.max_files:
        files = files[: args.max_files]
    kw_pat = keyword_pattern(config.CRYPTO_KEYWORDS)
    t0 = time.time()
    log(f"Cleaning X: {len(files)} file, periode {PERIOD_START} s.d. {PERIOD_END}")

    # ---------------- Tahap 1: aturan 1-4 per file ----------------
    month_counts = []   # DataFrame per batch: bulan x (dipindai + aturan 1-4)
    stage1_paths = []
    for i, path in enumerate(files, 1):
        name = os.path.splitext(os.path.basename(path))[0]
        out_path = os.path.join(INTERIM, f"{name}.parquet")
        writer = None
        pf = pq.ParquetFile(path)
        for batch in pf.iter_batches(batch_size=args.batch_size, columns=COLS):
            df = batch.to_pandas()
            kept, bulan, drop = stage1_batch(df, kw_pat)
            mc = pd.DataFrame({"dipindai": 1, **{k: v.astype(int) for k, v in drop.items()}},
                              index=df.index).groupby(bulan.to_numpy()).sum()
            month_counts.append(mc)
            kept["file_asal"] = name
            tbl = pa.Table.from_pandas(kept, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(out_path, tbl.schema, compression="zstd")
            writer.write_table(tbl)
        if writer is not None:
            writer.close()
            stage1_paths.append(out_path)
        log(f"[Tahap 1 {i}/{len(files)}] {name} selesai ({time.time() - t0:.0f} dtk)")

    counts = pd.concat(month_counts).groupby(level=0).sum()

    # ---------------- Tahap 2: spam & duplikat global ----------------
    keys = pd.concat([pq.read_table(p, columns=["h", "tanggal_utc"]).to_pandas().assign(_f=j)
                      for j, p in enumerate(stage1_paths)], ignore_index=True)
    keys["bulan"] = keys["tanggal_utc"].str[:7]
    copies = keys["h"].map(keys["h"].value_counts())
    is_spam = (copies >= SPAM_MIN_COPIES).to_numpy()
    # duplikat dihitung hanya di antara baris non-spam (yang pertama disimpan)
    non_spam = keys[~is_spam]
    dup_non_spam = non_spam.duplicated(subset=["tanggal_utc", "h"])
    is_dup = np.zeros(len(keys), dtype=bool)
    is_dup[np.flatnonzero(~is_spam)[dup_non_spam.to_numpy()]] = True

    counts["spam"] = pd.Series(is_spam.astype(int)).groupby(keys["bulan"].to_numpy()).sum()
    counts["duplikat_hari_sama"] = pd.Series(is_dup.astype(int)).groupby(keys["bulan"].to_numpy()).sum()
    counts = counts.fillna(0).astype("int64")

    spam_hashes = set(keys.loc[is_spam, "h"].unique().tolist())
    spam_examples = {}
    offset = 0
    for j, p in enumerate(stage1_paths):
        df = pq.read_table(p).to_pandas()
        n = len(df)
        keep = ~(is_spam[offset:offset + n] | is_dup[offset:offset + n])
        for h, txt in df.loc[df["h"].isin(spam_hashes), ["h", "tweet_norm"]].drop_duplicates("h").itertuples(index=False):
            spam_examples.setdefault(h, txt)
        out = df[keep].drop(columns=["h"])
        out.to_parquet(os.path.join(OUT_X, f"part-{j:02d}.parquet"), index=False, compression="zstd")
        offset += n
        log(f"[Tahap 2 {j + 1}/{len(stage1_paths)}] part-{j:02d}: {int(keep.sum()):,} tweet disimpan")

    # ---------------- Catatan ----------------
    counts["disimpan"] = counts["dipindai"] - counts[STEPS].sum(axis=1)
    counts = counts[["dipindai"] + STEPS + ["disimpan"]].sort_index()
    counts.index.name = "bulan"
    counts.to_csv(os.path.join(CLEAN_DIR, "x_log_per_bulan.csv"), encoding="utf-8-sig")

    vc = keys.loc[is_spam, "h"].value_counts()
    pd.DataFrame({"salinan": vc.values, "teks_ternormalisasi": [spam_examples.get(h, "") for h in vc.index]}) \
        .to_csv(os.path.join(CLEAN_DIR, "x_spam_dibuang.csv"), index=False, encoding="utf-8-sig")

    total = counts.sum()
    per_src = pd.concat([pq.read_table(os.path.join(OUT_X, f), columns=["sumber_perkiraan", "tanggal_utc"]).to_pandas()
                         for f in sorted(os.listdir(OUT_X)) if f.endswith(".parquet")])
    per_src["tahun"] = per_src["tanggal_utc"].str[:4]
    src_tab = pd.crosstab(per_src["sumber_perkiraan"], per_src["tahun"], margins=True, margins_name="total")
    ring = pd.DataFrame({"jumlah": total, "persen_dari_dipindai": (100 * total / total["dipindai"]).round(2)})
    ring.to_csv(os.path.join(CLEAN_DIR, "x_ringkasan.csv"), encoding="utf-8-sig")
    src_tab.to_csv(os.path.join(CLEAN_DIR, "x_ringkasan_sumber.csv"), encoding="utf-8-sig")

    cek = int(total["dipindai"] - total[STEPS].sum() - total["disimpan"])
    assert cek == 0 and int(total["disimpan"]) == len(per_src), "Jumlah tidak cocok! Laporkan ke Claude."

    log("\nRINGKASAN (semua bulan):")
    log(ring.to_string())
    log("\nTweet bersih per sumber perkiraan x tahun:")
    log(src_tab.to_string())
    in_period = counts.loc[(counts.index >= "2020-12") & (counts.index <= "2022-12")]
    log("\nPer bulan (periode penelitian):")
    log(in_period.to_string())
    log(f"\nCek: dipindai - semua yang dibuang = disimpan  -> cocok. ({time.time() - t0:.0f} dtk)")
    log(f"Hasil: {OUT_X}\\  |  log per bulan, daftar spam, ringkasan di {CLEAN_DIR}\\")


if __name__ == "__main__":
    main()
