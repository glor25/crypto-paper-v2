"""Konfigurasi bersama untuk semua skrip. Ubah nilai di sini, bukan di skrip."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # D:\crypto-paper-v2
DATA_DIR = os.path.join(ROOT, "data")
LOG_DIR = os.path.join(ROOT, "logs")

# Cache Hugging Face di folder proyek (bukan drive C). Harus di-set sebelum
# huggingface_hub di-import, jadi setiap skrip meng-import config lebih dulu.
# Sengaja MENIMPA HF_HOME dari pengaturan Windows (proyek lama memakai D:\crypto-paper\.hf_cache).
os.environ["HF_HOME"] = os.path.join(ROOT, ".hf_cache")

# ---- Data X ----
X_REPO = "ExponentialScience/DLT-Tweets"   # CC-BY-NC 4.0, sitasi DLT-Corpus (arXiv 2602.22045)
CRYPTO_KEYWORDS = [
    "bitcoin", "btc", "$btc", "#btc", "#bitcoin",
    "ethereum", "eth", "$eth", "#eth", "#ethereum",
    "crypto", "cryptocurrency", "cryptocurrencies", "#crypto",
]

# ---- Periode penelitian: BELUM DIPUTUSKAN ----
# Diisi setelah inspeksi dataset dan audit timestamp, lalu dicatat di log keputusan.
START_DATE = None
END_DATE = None

# ---- Harga ----
SYMBOLS = ["BTCUSDT", "ETHUSDT"]
KLINE_INTERVAL = "5m"

# ---- Telegram ----
# Kriteria (review D4): broadcast channel publik berbahasa Inggris, milik media /
# penyedia data / exchange, aktif sepanjang periode penelitian. Dicek ulang
# dengan --check sebelum scrape.
TELEGRAM_GROUPS = {
    "cointelegraph": "news",
    "watcherguru": "news",
    "wublockchainenglish": "news",
    "unfolded": "news",
    "whale_alert_io": "onchain",
    "glassnode": "onchain",
    "binance_announcements": "exchange",
    "Bybit_Announcements": "exchange",
}
TELEGRAM_CHANNELS = list(TELEGRAM_GROUPS)
