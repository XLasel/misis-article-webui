"""Recover empty network attempts, always keeping the first available capture."""

import asyncio
import json

from factors_capture import CACHE, POOL, async_playwright, shoot


async def retry():
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(channel="chrome", headless=True)
        limit = asyncio.Semaphore(3)

        async def resume(i, url):
            path = CACHE / f"{i:02d}" / "load.json"
            while not path.exists():
                await asyncio.sleep(2)
            for n in (1, 2):
                info = json.loads(path.read_text())
                if info["frames"] or info.get("error") not in ("Error", "TimeoutError"):
                    return
                saved = path.with_name(f"empty{n}.json")
                if saved.exists():
                    continue
                path.rename(saved)
                await shoot(browser, limit, i, url, 30000)

        await asyncio.gather(
            *(resume(i, u) for i, u in enumerate(json.loads(POOL.read_text()), 1))
        )
        await browser.close()


if __name__ == "__main__":
    asyncio.run(retry())
