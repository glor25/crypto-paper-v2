import os, asyncio
from datetime import datetime
from telethon import TelegramClient

async def main():
    async with TelegramClient("tg_session", int(os.environ["TG_API_ID"]), os.environ["TG_API_HASH"]) as c:
        print("Jam laptop sekarang (WIB):", datetime.now().astimezone())
        async for m in c.iter_messages("me", limit=3):
            print("ID", m.id, "| waktu dari Telegram:", m.date,
                  "| Unix time:", int(m.date.timestamp()), "| teks:", (m.text or "")[:40])

asyncio.run(main())
