"""Public viewports only. No locators, JS, style changes or DOM measurements."""

import asyncio
import hashlib
import json
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from urllib.parse import urlsplit

from playwright.async_api import Error, async_playwright

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "reports/price-factors"
POOL = ROOT / "experiments/price-factors/sites.json"


def host(url):
    return urlsplit(url).hostname.lower().removeprefix("www.").encode("idna").decode()


async def shoot(browser, limit, number, url, timeout=16000):
    async with limit:
        folder = CACHE / f"{number:02d}"
        folder.mkdir(parents=True, exist_ok=True)
        meta = folder / "load.json"
        if meta.exists():
            return
        ctx = await browser.new_context(
            viewport={"width": 1280, "height": 960},
            locale="ru-RU",
            device_scale_factor=1,
            accept_downloads=False,
        )
        row = {
            "url": url,
            "browser": browser.version,
            "playwright": version("playwright"),
            "utc": datetime.now(UTC).isoformat(),
            "frames": [],
        }
        try:
            page = await ctx.new_page()
            resp = await page.goto(url, wait_until="commit", timeout=timeout)
            row["status"] = resp.status
            if resp.status != 200 or "text/html" not in resp.headers.get(
                "content-type", ""
            ):
                raise ValueError("status")
            for i in range(4):
                if i:
                    await page.mouse.move(655, 556)
                    await page.mouse.wheel(0, 780)
                await page.wait_for_timeout(3800 if not i else 900)
                if host(page.url) != host(url) or not page.url.startswith("https://"):
                    raise ValueError("redirect")
                buf = await page.screenshot(timeout=12000)
                digest = hashlib.sha256(buf).hexdigest()
                if digest in row["frames"]:
                    break
                (folder / f"{i}.png").write_bytes(buf)
                row["frames"].append(digest)
        except (Error, ValueError, OSError) as exc:
            row["reason"] = str(exc).splitlines()[0].split(" at https")[0][:100]
            row["error"] = (
                str(exc)[:65] if isinstance(exc, ValueError) else type(exc).__name__
            )
        finally:
            await ctx.close()
        meta.write_text(json.dumps(row, ensure_ascii=False, indent=2) + "\n")
        print(number, host(url), len(row["frames"]), row.get("error", ""), flush=True)


async def main(reserve=False):
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(channel="chrome", headless=True)
        limit = asyncio.Semaphore(6 if reserve else 5)
        urls = json.loads(
            (POOL.with_name("reserve.json") if reserve else POOL).read_text()
        )
        start = 1 + (len(json.loads(POOL.read_text())) if reserve else 0)
        await asyncio.gather(
            *(shoot(browser, limit, n, u) for n, u in enumerate(urls, start))
        )
        await browser.close()


if __name__ == "__main__":
    import sys

    asyncio.run(main("--reserve" in sys.argv))
