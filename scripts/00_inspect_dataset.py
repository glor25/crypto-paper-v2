"""Langkah 2 — Inspeksi rinci dataset DLT-Tweets (lihat isi, tanpa membuang apa pun).

Membaca file LOKAL hasil Langkah 1 (unduhan) di data\\raw\\dlt_tweets\\data\\.
Tidak menghubungi Hugging Face.

Yang dilakukan:
  1. Mencatat versi dataset dan daftar file (dari logs\\01_download_dlt_tweets.json)
     dan menyalin README dataset.
  2. (dihapus: unduhan sudah dilakukan di Langkah 1)
  3. Untuk setiap file: jumlah baris, jumlah row group, skema kolom.
  4. Untuk setiap kolom (gabungan semua file): tipe, jumlah kosong/null,
     contoh nilai; kolom teks -> statistik panjang; kolom angka -> min/rata/maks;
     kolom dengan sedikit nilai unik -> tabel frekuensi lengkap.
  5. Contoh baris: 20 baris pertama + 20 baris acak (seed tetap) per file, ke CSV
     yang bisa dibuka di Excel (UTF-8).

Output: data\\inspect\\
  repo_files.csv, dataset_README.md, files.csv, schema.txt,
  kolom_ringkasan.csv, frekuensi_<kolom>.csv, contoh_<file>.csv

Cara pakai (PowerShell, di D:\\crypto-paper-v2, venv aktif):
  python scripts\\00_inspect_dataset.py --max-files 1   # uji coba 1 file
  python scripts\\00_inspect_dataset.py                 # semua 14 file
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402  (harus sebelum huggingface_hub: mengatur HF_HOME)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT_DIR = os.path.join(config.DATA_DIR, "inspect")
RAW_DIR = os.path.join(config.DATA_DIR, "raw", "dlt_tweets")          # hasil Langkah 1
DOWNLOAD_LOG = os.path.join(config.LOG_DIR, "01_download_dlt_tweets.json")
MAX_UNIQUE_FOR_FREQ = 50     # kolom dengan nilai unik <= ini dibuat tabel frekuensinya
TRACK_UNIQUE_LIMIT = 10_000  # berhenti menghitung nilai unik setelah ini (hemat RAM)
SAMPLE_N = 20
SEED = 42


class ColStats:
    """Mengumpulkan statistik satu kolom secara bertahap, batch demi batch."""

    def __init__(self, name, dtype):
        self.name, self.dtype = name, dtype
        self.n = self.null = self.empty = 0
        self.uniq = {}           # nilai -> jumlah, selama belum melewati batas
        self.too_many = False
        self.len_hist = np.zeros(0, dtype="int64")   # histogram panjang teks
        self.num_min, self.num_max, self.num_sum, self.num_n = np.inf, -np.inf, 0.0, 0
        self.examples = []

    def update(self, s):
        self.n += len(s)
        isnull = s.isna()
        self.null += int(isnull.sum())
        s = s[~isnull]
        if s.empty:
            return
        if len(self.examples) < 5:
            for v in s.drop_duplicates().head(5 - len(self.examples)):
                self.examples.append(str(v)[:120])

        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            v = pd.to_numeric(s, errors="coerce").dropna()
            if len(v):
                self.num_min = min(self.num_min, float(v.min()))
                self.num_max = max(self.num_max, float(v.max()))
                self.num_sum += float(v.sum())
                self.num_n += len(v)
        else:
            st = s.astype(str)
            self.empty += int((st.str.strip() == "").sum())
            lens = st.str.len().to_numpy()
            h = np.bincount(lens)
            if len(h) > len(self.len_hist):
                self.len_hist = np.pad(self.len_hist, (0, len(h) - len(self.len_hist)))
            self.len_hist[: len(h)] += h

        if not self.too_many:
            for k, c in s.astype(str).value_counts().items():
                self.uniq[k] = self.uniq.get(k, 0) + int(c)
            if len(self.uniq) > TRACK_UNIQUE_LIMIT:
                self.too_many, self.uniq = True, {}

    def _len_pct(self, q):
        total = self.len_hist.sum()
        if total == 0:
            return None
        return int(np.searchsorted(np.cumsum(self.len_hist), q * total))

    def row(self):
        r = {
            "kolom": self.name, "tipe": self.dtype, "baris": self.n,
            "null": self.null, "string_kosong": self.empty,
            "nilai_unik": f">{TRACK_UNIQUE_LIMIT:,}" if self.too_many else len(self.uniq),
            "contoh": " | ".join(self.examples),
        }
        if self.num_n:
            r.update(angka_min=self.num_min, angka_rata=self.num_sum / self.num_n, angka_maks=self.num_max)
        if self.len_hist.sum():
            r.update(panjang_min=self._len_pct(0.0), panjang_median=self._len_pct(0.5),
                     panjang_p95=self._len_pct(0.95), panjang_maks=len(self.len_hist) - 1)
        return r


class NestedStats:
    """Kolom bertipe daftar/struktur (mis. sentiment_class): cukup hitung null dan ambil contoh.
    Mengubahnya ke pandas sangat lambat, jadi dibaca langsung dari pyarrow."""

    def __init__(self, name, dtype):
        self.name, self.dtype = name, dtype
        self.n = self.null = 0
        self.examples = []

    def update_arrow(self, arr):
        self.n += len(arr)
        self.null += arr.null_count
        if len(self.examples) < 3:
            for v in arr.slice(0, 3 - len(self.examples)).to_pylist():
                self.examples.append(str(v)[:200])

    def row(self):
        return {"kolom": self.name, "tipe": self.dtype, "baris": self.n, "null": self.null,
                "string_kosong": None, "nilai_unik": "(kolom bersarang, tidak dihitung)",
                "contoh": " | ".join(self.examples)}


def main():
    import glob
    import json
    import shutil

    import pyarrow as pa
    import pyarrow.parquet as pq

    ap = argparse.ArgumentParser()
    ap.add_argument("--max-files", type=int, default=0, help="proses N file pertama saja (uji coba)")
    ap.add_argument("--batch-size", type=int, default=50_000)
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()

    # 1. Versi dataset + daftar file dari catatan unduhan, README disalin
    with open(DOWNLOAD_LOG, encoding="utf-8") as f:
        dl = json.load(f)
    repo_files = pd.DataFrame(dl["files"])
    repo_files.to_csv(os.path.join(OUT_DIR, "repo_files.csv"), index=False)
    print(f"Dataset {dl['repo']}, versi (commit) {dl['revision']}")
    print(f"Catatan unduhan: {int(repo_files['cocok'].sum())}/{len(repo_files)} file cocok (ukuran + SHA-256)\n", flush=True)
    readme = os.path.join(RAW_DIR, "README.md")
    if os.path.exists(readme):
        shutil.copyfile(readme, os.path.join(OUT_DIR, "dataset_README.md"))

    files = sorted(glob.glob(os.path.join(RAW_DIR, "data", "*.parquet")))
    if not files:
        sys.exit(f"Tidak ada file parquet di {os.path.join(RAW_DIR, 'data')}. Jalankan Langkah 1 (unduh) dulu.")
    if args.max_files:
        files = files[: args.max_files]

    # 2-5. Per file
    file_rows, stats, schemas = [], {}, []
    rng = np.random.default_rng(SEED)
    for i, local in enumerate(files, 1):
        fname = os.path.basename(local)
        print(f"[{i}/{len(files)}] {fname}: membaca ...", flush=True)
        pf = pq.ParquetFile(local)
        n_rows = pf.metadata.num_rows
        file_rows.append({"file": fname, "baris": n_rows, "row_group": pf.num_row_groups,
                          "kolom": len(pf.schema_arrow.names),
                          "ukuran_MB": round(os.path.getsize(local) / 1e6, 1)})
        schemas.append(f"== {fname}\n{pf.schema_arrow}\n")

        # baris acak: pilih indeks dulu, ambil saat batch lewat
        pick = set(rng.choice(n_rows, size=min(SAMPLE_N, n_rows), replace=False).tolist())
        head_rows, rand_rows, offset = [], [], 0
        schema = pf.schema_arrow
        nested = [c for c in schema.names if pa.types.is_nested(schema.field(c).type)]
        flat = [c for c in schema.names if c not in nested]

        def rows_as_frame(batch, idx):
            """Ambil baris tertentu (semua kolom) sebagai DataFrame; kolom bersarang jadi teks."""
            sub = batch.take(pa.array(idx, pa.int64()))
            out = sub.select(flat).to_pandas()
            for c in nested:
                out[c] = [str(v) for v in sub.column(c).to_pylist()]
            return out[schema.names]

        for batch in pf.iter_batches(batch_size=args.batch_size):
            df = batch.select(flat).to_pandas()
            for col in flat:
                if col not in stats:
                    stats[col] = ColStats(col, str(schema.field(col).type))
                stats[col].update(df[col])
            for col in nested:
                if col not in stats:
                    stats[col] = NestedStats(col, str(schema.field(col).type))
                stats[col].update_arrow(batch.column(col))
            need = SAMPLE_N - sum(len(h) for h in head_rows)
            if need > 0:
                head_rows.append(rows_as_frame(batch, list(range(min(need, batch.num_rows)))))
            idx = sorted(j - offset for j in pick if offset <= j < offset + batch.num_rows)
            if idx:
                rand_rows.append(rows_as_frame(batch, idx).assign(_baris_ke=[offset + j for j in idx]))
            offset += batch.num_rows
            print(f"  {offset:,}/{n_rows:,} baris dibaca", end="\r", flush=True)

        stem = os.path.splitext(os.path.basename(fname))[0]
        sample = pd.concat([pd.concat(head_rows).assign(_jenis="awal"),
                            pd.concat(rand_rows).assign(_jenis="acak")], ignore_index=True)
        sample.to_csv(os.path.join(OUT_DIR, f"contoh_{stem}.csv"), index=False, encoding="utf-8-sig")
        print(f"  selesai: {n_rows:,} baris ({time.time() - t0:.0f} dtk sejak mulai)          ")

    # Simpan ringkasan
    files_df = pd.DataFrame(file_rows)
    files_df.to_csv(os.path.join(OUT_DIR, "files.csv"), index=False)
    with open(os.path.join(OUT_DIR, "schema.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(schemas))
    summary = pd.DataFrame([s.row() for s in stats.values()])
    summary.to_csv(os.path.join(OUT_DIR, "kolom_ringkasan.csv"), index=False, encoding="utf-8-sig")
    for s in stats.values():
        if isinstance(s, ColStats) and not s.too_many and 0 < len(s.uniq) <= MAX_UNIQUE_FOR_FREQ:
            (pd.Series(s.uniq, name="jumlah").sort_values(ascending=False)
             .rename_axis(s.name).to_csv(os.path.join(OUT_DIR, f"frekuensi_{s.name}.csv"), encoding="utf-8-sig"))

    # Tampilkan di terminal
    pd.set_option("display.width", 200, "display.max_columns", 20, "display.max_colwidth", 60)
    print(f"\nTOTAL: {files_df['baris'].sum():,} baris dalam {len(files_df)} file\n")
    print("Skema file pertama:")
    print(schemas[0])
    show = ["kolom", "tipe", "baris", "null", "string_kosong", "nilai_unik"]
    show += [c for c in ["panjang_median", "panjang_p95", "panjang_maks", "angka_min", "angka_maks"] if c in summary]
    print("Ringkasan kolom:")
    print(summary[show].to_string(index=False))
    for s in stats.values():
        if isinstance(s, ColStats) and not s.too_many and 0 < len(s.uniq) <= MAX_UNIQUE_FOR_FREQ:
            print(f"\nFrekuensi '{s.name}':")
            print(pd.Series(s.uniq).sort_values(ascending=False).head(15).to_string())
    print(f"\nSemua hasil di {OUT_DIR}  ({time.time() - t0:.0f} dtk)")


if __name__ == "__main__":
    main()
