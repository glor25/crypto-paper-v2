"""Langkah 5 — Telegram: cek 8 channel, lalu ambil (scrape) pesannya.

Waktu pesan dari server Telegram = UTC (sudah dibuktikan dengan cek_utc_telegram.py:
pesan 16:42:58 WIB terbaca 09:42:58+00:00).

Desain B (harian, latih 2021, uji 2022). Rentang ambil dibuat sedikit lebih lebar:
  SCRAPE_START = 2020-12-01 (cadangan 1 bulan untuk fitur hari-hari pertama 2021)
  SCRAPE_END   = 2023-01-01 (tidak termasuk)
Data mentah tidak diubah; pemotongan dan cleaning dilakukan di langkah berikutnya.

Dua mode:
  --check   Hanya mengecek setiap channel: ada/tidak, jenisnya, tanggal pesan PERTAMA
            di channel itu (seluruh riwayat), pesan terakhir, perkiraan jumlah pesan.
            Menjawab Revisi 1 D4/L8: channel mana yang aktif sepanjang periode.
  (tanpa)   Mengambil semua pesan di rentang di atas, satu file CSV per channel.
            Channel yang sudah selesai dilewati (aman dijalankan ulang); --force untuk ulang.

Sebelum menjalankan (PowerShell, di D:\\crypto-paper-v2, venv aktif):
  $env:TG_API_ID="..."; $env:TG_API_HASH="..."     (jangan dibagikan ke siapa pun)
  python scripts\\03_scrape_telegram.py --check
  python scripts\\03_scrape_telegram.py

Memakai file sesi tg_session.session di D:\\crypto-paper-v2 (sudah dibuat saat cek UTC),
jadi tidak perlu login ulang. File sesi = akses akun Telegram: jangan dibagikan/di-commit.

Output:
  data\\raw\\telegram\\channel_check.csv            hasil --check
  data\\raw\\telegram\\<channel>.csv                pesan mentah per channel
  data\\raw\\telegram\\ringkasan_scrape.csv         jumlah pesan per channel per tahun
  logs\\03_scrape_telegram.log                      catatan proses
"""
import argparse
import asyncio
import csv
import os
import sys
from collections import Counter
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config  # noqa: E402

SCRAPE_START = datetime(2020, 12, 1, tzinfo=timezone.utc)
SCRAPE_END = datetime(2023, 1, 1, tzinfo=timezone.utc)   # tidak termasuk

OUT_DIR = os.path.join(config.DATA_DIR, "raw", "telegram")
LOG_PATH = os.path.join(config.LOG_DIR, "03_scrape_telegram.log")
SESSION = os.path.join(config.ROOT, "tg_session")

FIELDS = ["channel", "group", "msg_id", "date_utc", "text", "views", "forwards", "replies",
          "has_media", "media_type", "is_forward", "fwd_from_id", "edit_date_utc", "grouped_id"]


def log(msg):
    print(msg, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(f"{datetime.now(timezone.utc):%Y-%m-%d %H:%M:%S} UTC  {msg}\n")


def iso(dt):
    return dt.astimezone(timezone.utc).isoformat() if dt else ""


def message_row(channel, group, m):
    """Satu pesan -> satu baris CSV. Pesan layanan (mis. 'channel dibuat') tidak punya
    sebagian atribut, jadi semua dibaca dengan getattr."""
    g = lambda name: getattr(m, name, None)  # noqa: E731
    fwd = g("fwd_from")
    fwd_id = ""
    if fwd is not None and getattr(fwd, "from_id", None) is not None:
        peer = fwd.from_id
        fwd_id = getattr(peer, "channel_id", None) or getattr(peer, "user_id", None) or ""
    media, replies = g("media"), g("replies")
    return {
        "channel": channel,
        "group": group,
        "msg_id": m.id,
        "date_utc": iso(m.date),
        "text": g("message") or "",                   # teks mentah tanpa format markdown
        "views": g("views") if g("views") is not None else "",
        "forwards": g("forwards") if g("forwards") is not None else "",
        "replies": replies.replies if replies is not None else "",
        "has_media": media is not None,
        "media_type": type(media).__name__ if media is not None else "",
        "is_forward": fwd is not None,
        "fwd_from_id": fwd_id,
        "edit_date_utc": iso(g("edit_date")),
        "grouped_id": g("grouped_id") or "",
    }


async def check_channels(client, channels):
    from telethon.tl.types import Channel

    rows = []
    for ch in channels:
        row = {"channel": ch, "group": config.TELEGRAM_GROUPS.get(ch, "")}
        try:
            ent = await client.get_entity(ch)
            row["judul"] = getattr(ent, "title", "")
            row["jenis"] = ("broadcast" if getattr(ent, "broadcast", False) else "grup") if isinstance(ent, Channel) else type(ent).__name__
            first = await client.get_messages(ent, limit=1, reverse=True)
            last = await client.get_messages(ent, limit=1)
            row["pesan_pertama_utc"] = iso(first[0].date) if first else ""
            row["pesan_terakhir_utc"] = iso(last[0].date) if last else ""
            row["perkiraan_total_pesan"] = getattr(last, "total", "")
            aktif = bool(first) and first[0].date <= SCRAPE_START
            row["aktif_sejak_awal_periode"] = aktif
            row["status"] = "OK"
        except Exception as e:  # channel tidak ada / privat / diganti nama
            row["status"] = f"GAGAL: {type(e).__name__}: {e}"
        rows.append(row)
        log(f"{ch:24s} {row.get('status')}  pertama {row.get('pesan_pertama_utc', '-')}  "
            f"terakhir {row.get('pesan_terakhir_utc', '-')}  total ~{row.get('perkiraan_total_pesan', '-')}")

    path = os.path.join(OUT_DIR, "channel_check.csv")
    keys = ["channel", "group", "judul", "jenis", "pesan_pertama_utc", "pesan_terakhir_utc",
            "perkiraan_total_pesan", "aktif_sejak_awal_periode", "status"]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    log(f"\nHasil cek disimpan: {path}")


async def scrape_channel(client, ch, force):
    group = config.TELEGRAM_GROUPS.get(ch, "")
    path = os.path.join(OUT_DIR, f"{ch}.csv")
    if os.path.exists(path) and not force:
        log(f"{ch}: sudah ada, dilewati (pakai --force untuk mengambil ulang)")
        return read_counts(path)

    tmp = path + ".tmp"
    n, per_year = 0, Counter()
    ent = await client.get_entity(ch)
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        # reverse=True + offset_date: mulai dari SCRAPE_START, maju ke depan
        async for m in client.iter_messages(ent, reverse=True, offset_date=SCRAPE_START):
            if m.date >= SCRAPE_END:
                break
            if m.date < SCRAPE_START:
                continue
            w.writerow(message_row(ch, group, m))
            n += 1
            per_year[m.date.year] += 1
            if n % 2000 == 0:
                print(f"  {ch}: {n:,} pesan, sampai {m.date:%Y-%m-%d}", end="\r", flush=True)
    os.replace(tmp, path)
    log(f"{ch}: {n:,} pesan  " + "  ".join(f"{y}: {c:,}" for y, c in sorted(per_year.items())))
    return per_year


def read_counts(path):
    per_year = Counter()
    csv.field_size_limit(10**9)
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            per_year[int(row["date_utc"][:4])] += 1
    return per_year


async def main_async(args):
    from telethon import TelegramClient

    api_id, api_hash = os.environ.get("TG_API_ID"), os.environ.get("TG_API_HASH")
    if not api_id or not api_hash:
        sys.exit('Set dulu: $env:TG_API_ID="..."; $env:TG_API_HASH="..."')
    channels = args.channels or config.TELEGRAM_CHANNELS

    async with TelegramClient(SESSION, int(api_id), api_hash) as client:
        client.flood_sleep_threshold = 300   # tunggu otomatis kalau Telegram minta jeda (FloodWait)
        if args.check:
            log(f"Cek {len(channels)} channel (periode ambil {SCRAPE_START:%Y-%m-%d} s.d. sebelum {SCRAPE_END:%Y-%m-%d})")
            await check_channels(client, channels)
            return
        log(f"Scrape {len(channels)} channel, {SCRAPE_START:%Y-%m-%d} s.d. sebelum {SCRAPE_END:%Y-%m-%d} (UTC)")
        summary = []
        for ch in channels:
            try:
                per_year = await scrape_channel(client, ch, args.force)
                summary.append({"channel": ch, "group": config.TELEGRAM_GROUPS.get(ch, ""),
                                "total": sum(per_year.values()),
                                **{str(y): per_year.get(y, 0) for y in (2020, 2021, 2022)}})
            except Exception as e:
                log(f"{ch}: GAGAL {type(e).__name__}: {e}")
        path = os.path.join(OUT_DIR, "ringkasan_scrape.csv")
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=["channel", "group", "total", "2020", "2021", "2022"])
            w.writeheader()
            w.writerows(summary)
        log(f"\nRingkasan disimpan: {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="hanya cek channel, tidak mengambil pesan")
    ap.add_argument("--channels", nargs="*", help="channel tertentu saja (default: semua di config.py)")
    ap.add_argument("--force", action="store_true", help="ambil ulang channel yang sudah selesai")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(config.LOG_DIR, exist_ok=True)
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
