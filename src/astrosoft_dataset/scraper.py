#!/usr/bin/env python3
"""
Astro-Databank scraper that saves one JSONL file per Special:AllPages listing page.

- For each Special:AllPages screen:
  * collect article links under #mw-content-text (skipping Special/Help)
  * visit each article, save its raw HTML, and extract a structured record
  * write them to one JSONL file named from the page's ?from= query
- After finishing a page, follow the "Next page (...)" link.
- Resume behavior: if a JSONL file for a page already exists, skip that page.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urljoin, urlparse

from astrosoft_dataset.wikipedia import (
    choose_primary_wikipedia_url,
    normalize_subject_text,
    wikipedia_title_from_url,
)

import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter, Retry
from tqdm import tqdm

try:
    from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
    from playwright.sync_api import sync_playwright
except ImportError:  # pragma: no cover - handled at runtime when feature is used
    PlaywrightTimeoutError = RuntimeError
    sync_playwright = None

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/119.0.0.0 Safari/537.36 (+research contact: you@example.com)"
    )
}


def mk_session() -> requests.Session:
    session = requests.Session()
    retries = Retry(
        total=5,
        backoff_factor=0.6,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET", "HEAD"],
    )
    session.mount("https://", HTTPAdapter(max_retries=retries))
    session.mount("http://", HTTPAdapter(max_retries=retries))
    session.headers.update(HEADERS)
    return session


def get_html(session: requests.Session, url: str) -> str:
    response = session.get(url, timeout=30)
    response.raise_for_status()
    return response.text


def get_soup(session: requests.Session, url: str) -> BeautifulSoup:
    return BeautifulSoup(get_html(session, url), "html.parser")


def absolute(base: str, href: str) -> str:
    return urljoin(base, href or "")


def clean_text(value: str) -> str:
    return re.sub(r"\s+", " ", (value or "").strip())


def blocked_response_reason(html: str) -> str | None:
    text = html or ""
    lowered = text.lower()
    if "checking your browser" in lowered:
        return "anti-bot challenge page"
    if "<title>one moment...</title>" in lowered:
        return "challenge interstitial"
    if "*** enable javascript to proceed ***" in lowered:
        return "javascript-required challenge page"
    return None


def is_astro_article_url(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.netloc.lower().endswith("astro.com") and "/astro-databank/" in parsed.path


class AstroArticleFetcher:
    def __init__(
        self,
        *,
        session: requests.Session,
        use_playwright: bool,
        playwright_headless: bool,
        playwright_timeout_ms: int,
    ) -> None:
        self.session = session
        self.use_playwright = use_playwright
        self.playwright_headless = playwright_headless
        self.playwright_timeout_ms = playwright_timeout_ms
        self._playwright = None
        self._browser = None
        self._context = None

    def __enter__(self) -> "AstroArticleFetcher":
        if self.use_playwright:
            if sync_playwright is None:
                raise RuntimeError(
                    "Playwright is required for Astro article fetching. "
                    "Install dependencies and run 'playwright install chromium'."
                )
            self._playwright = sync_playwright().start()
            self._browser = self._playwright.chromium.launch(headless=self.playwright_headless)
            self._context = self._browser.new_context(
                user_agent=HEADERS["User-Agent"],
                viewport={"width": 1440, "height": 1024},
            )
            self._context.set_default_timeout(self.playwright_timeout_ms)
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._context is not None:
            self._context.close()
        if self._browser is not None:
            self._browser.close()
        if self._playwright is not None:
            self._playwright.stop()

    def fetch_html(self, url: str) -> str:
        if self.use_playwright and is_astro_article_url(url):
            return self._fetch_html_with_playwright(url)
        return get_html(self.session, url)

    def _fetch_html_with_playwright(self, url: str) -> str:
        if self._context is None:
            raise RuntimeError("Playwright browser context is not initialized")

        page = self._context.new_page()
        try:
            page.goto(url, wait_until="domcontentloaded")

            # Astro may first serve a JS challenge page and then redirect to the article.
            for _ in range(3):
                try:
                    page.wait_for_selector("#mw-content-text, #firstHeading", timeout=5000)
                    break
                except PlaywrightTimeoutError:
                    pass

                html = page.content()
                if not blocked_response_reason(html):
                    break
                page.wait_for_timeout(2000)

            page.wait_for_load_state("networkidle", timeout=self.playwright_timeout_ms)
            html = page.content()
            if reason := blocked_response_reason(html):
                raise RuntimeError(f"Playwright fetched blocked page: {reason}")
            return html
        finally:
            page.close()


def find_content_root(soup: BeautifulSoup):
    root = soup.select_one("#mw-content-text")
    parser_output = root.select_one(".mw-parser-output") if root else None
    return parser_output or root or soup


def slugify(value: str) -> str:
    value = value.strip()
    value = re.sub(r"\s+", "_", value)
    value = re.sub(r"[^A-Za-z0-9_.-]+", "_", value)
    value = re.sub(r"_+", "_", value)
    return value.strip("_") or "from_START"


def page_from_param(url: str) -> str:
    query = parse_qs(urlparse(url).query)
    return query.get("from", ["from_START"])[0]


def page_filename_for_url(url: str, outdir: Path) -> Path:
    return outdir / f"{slugify(page_from_param(url))}.jsonl"


def article_slug_from_url(url: str) -> str:
    parsed = urlparse(url)
    query = parse_qs(parsed.query)
    if title := query.get("title", []):
        return slugify(title[0].rsplit("/", 1)[-1])
    if parsed.path:
        tail = parsed.path.rstrip("/").rsplit("/", 1)[-1]
        if tail and tail != "index.php":
            return slugify(tail)
    return slugify(url)


def article_html_path(url: str, html_dir: Path) -> Path:
    digest = hashlib.sha1(url.encode("utf-8")).hexdigest()[:10]
    return html_dir / f"{article_slug_from_url(url)}__{digest}.html"


def base_url_of(url: str) -> str:
    parsed = urlparse(url)
    return f"{parsed.scheme}://{parsed.netloc}/"


def next_page_url(soup: BeautifulSoup, current_url: str) -> str | None:
    base = base_url_of(current_url)
    for anchor in soup.select("#mw-content-text a"):
        if anchor.get_text(strip=True).startswith("Next page"):
            return absolute(base, anchor.get("href"))
    return None


def list_entry_urls_from_allpages(soup: BeautifulSoup, current_url: str) -> list[str]:
    base = base_url_of(current_url)
    urls: list[str] = []
    content = soup.select_one("#mw-content-text")
    if not content:
        return urls

    for item in content.select("ul li"):
        item_classes = item.get("class") or []
        if "allpagesredirect" in item_classes:
            continue
        anchor = item.select_one("a")
        if not anchor:
            continue
        anchor_classes = anchor.get("class") or []
        if "mw-redirect" in anchor_classes:
            continue
        href = anchor.get("href", "")
        if "Special:" in href or "index.php?title=Special:" in href or "Help:" in href:
            continue
        url = absolute(base, href)
        if "/astro-databank/" in url:
            urls.append(url)
    return urls


RE_GENDER = re.compile(r"\bGender\W*:\s*([MF])\b", re.I)
RE_BIRTHNAME = re.compile(r"\bBirthname\s+(.+)", re.I)
RE_BORN_LINE = re.compile(r"\bborn on\s+([0-9]{1,2}\s+\w+\s+\d{4})\s+at\s+([0-2]?\d:[0-5]\d)", re.I)
RE_PLACE = re.compile(r"\bPlace\s+(.+?),\s*([0-9]{1,2}[ns][0-9]{2}),\s*([0-9]{1,3}[ew][0-9]{2})", re.I)
RE_TZ = re.compile(r"\bTimezone\s+([^\n]+)", re.I)
RE_DSRC = re.compile(r"\bData source\s+(.+?)\s+(Rodden Rating|$)", re.I)
RE_RODDEN = re.compile(r"\bRodden Rating\s+([A-Z]{1,2})\b", re.I)
RE_COLLECTOR = re.compile(r"\bCollector\W*:\s*([^\n]+)", re.I)
RE_ASTRO = re.compile(
    r"Astrology data.*?(\d{1,2}°\d{2})\s+([A-Za-z]+).*?(\d{1,2}°\d{2})\s+([A-Za-z]+).*?Asc\.\s*(\d{1,2}°\d{2})\s+([A-Za-z]+)",
    re.I | re.S,
)


def parse_header_block(text: str) -> dict:
    record = {
        "name": None,
        "gender": None,
        "birthname": None,
        "birth": {
            "date": None,
            "time_24h": None,
            "place_text": None,
            "lat_token": None,
            "lon_token": None,
            "timezone_text": None,
        },
        "data_source": None,
        "rodden_rating": None,
        "collector": None,
        "astro_data": {"sun": None, "moon": None, "asc": None},
    }

    if match := RE_GENDER.search(text):
        record["gender"] = match.group(1).upper()
    if match := RE_BIRTHNAME.search(text):
        record["birthname"] = clean_text(match.group(1))
    if match := RE_BORN_LINE.search(text):
        record["birth"]["date"] = clean_text(match.group(1))
        record["birth"]["time_24h"] = match.group(2)
    if match := RE_PLACE.search(text):
        record["birth"]["place_text"] = clean_text(match.group(1))
        record["birth"]["lat_token"] = match.group(2)
        record["birth"]["lon_token"] = match.group(3)
    if match := RE_TZ.search(text):
        record["birth"]["timezone_text"] = clean_text(match.group(1))
    if match := RE_DSRC.search(text):
        record["data_source"] = clean_text(match.group(1))
    if match := RE_RODDEN.search(text):
        record["rodden_rating"] = match.group(1)
    if match := RE_COLLECTOR.search(text):
        record["collector"] = clean_text(match.group(1))
    if match := RE_ASTRO.search(text):
        record["astro_data"] = {
            "sun": f"{match.group(1)} {match.group(2)}",
            "moon": f"{match.group(3)} {match.group(4)}",
            "asc": f"{match.group(5)} {match.group(6)}",
        }
    return record


def extract_section_text(content_root, start_h2_text: str) -> str:
    header = None
    for h2 in content_root.select("h2"):
        if start_h2_text.lower() in h2.get_text(strip=True).lower():
            header = h2
            break
    if not header:
        return ""

    parts: list[str] = []
    for sibling in header.find_all_next():
        if sibling.name == "h2":
            break
        if sibling.name in {"p", "div"}:
            text = sibling.get_text(" ", strip=True)
            if text:
                parts.append(text)
    return "\n".join(parts).strip()


def extract_section_bullets(content_root, start_h2_text: str) -> list[str]:
    header = None
    for h2 in content_root.select("h2"):
        if start_h2_text.lower() in h2.get_text(strip=True).lower():
            header = h2
            break
    if not header:
        return []

    items: list[str] = []
    for sibling in header.find_all_next():
        if sibling.name == "h2":
            break
        if sibling.name in {"ul", "ol"}:
            for item in sibling.select("li"):
                text = item.get_text(" ", strip=True)
                if text:
                    items.append(text)
    return items


def extract_categories_box(soup: BeautifulSoup) -> list[str]:
    categories: list[str] = []
    cat_box = soup.select_one("#mw-normal-catlinks")
    if not cat_box:
        return categories
    for item in cat_box.select("li"):
        text = item.get_text(" ", strip=True)
        if text:
            categories.append(text)
    return categories


def extract_wikipedia_candidates(soup: BeautifulSoup, current_url: str) -> list[str]:
    content = find_content_root(soup)
    seen: set[str] = set()
    candidates: list[str] = []

    for anchor in content.select("a[href]"):
        href = anchor.get("href", "")
        absolute_href = absolute(current_url, href)
        parsed = urlparse(absolute_href)
        host = parsed.netloc.lower()
        if "wikipedia.org" in host:
            normalized = parsed._replace(fragment="").geturl()
            if normalized not in seen:
                seen.add(normalized)
                candidates.append(normalized)
    return candidates


def parse_article_html(url: str, html: str) -> dict:
    soup = BeautifulSoup(html, "html.parser")
    content = find_content_root(soup)

    title_el = soup.select_one("#firstHeading")
    title = clean_text(title_el.get_text()) if title_el else None

    header_text_parts: list[str] = []
    for node in content.children:
        if getattr(node, "name", None) == "h2":
            break
        if getattr(node, "get_text", None):
            header_text_parts.append(node.get_text(" ", strip=True))
    header_text = clean_text("\n".join(part for part in header_text_parts if part))
    header = parse_header_block(header_text)

    if not header.get("name"):
        match = re.search(r"\bName\s+(.+?)(?:\s+Gender|\n|$)", header_text, re.I)
        header["name"] = clean_text(match.group(1)) if match else title

    wikipedia_candidates = extract_wikipedia_candidates(soup, url)

    return {
        "title": title,
        "url": url,
        "wikipedia_url": choose_primary_wikipedia_url(
            wikipedia_candidates,
            subject_name=header.get("name"),
            page_title=title,
            birthname=header.get("birthname"),
        ),
        "wikipedia_candidates": wikipedia_candidates,
        **header,
        "biography": extract_section_text(content, "Biography"),
        "relationships": extract_section_bullets(content, "Relationships"),
        "events": extract_section_bullets(content, "Events"),
        "source_notes": extract_section_text(content, "Source Notes"),
        "categories_textual": extract_section_bullets(content, "Categories"),
        "catlinks": extract_categories_box(soup),
    }


def crawl(
    start_url: str,
    outdir: Path,
    html_dir: Path,
    delay: float,
    max_pages: int,
    max_articles_per_page: int,
    force: bool,
    use_playwright: bool,
    playwright_headless: bool,
    playwright_timeout_ms: int,
) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    html_dir.mkdir(parents=True, exist_ok=True)
    session = mk_session()
    pages_progress = tqdm(
        total=max_pages or None,
        desc="pages",
        unit="page",
    )

    current = start_url
    pages_done = 0

    try:
        with AstroArticleFetcher(
            session=session,
            use_playwright=use_playwright,
            playwright_headless=playwright_headless,
            playwright_timeout_ms=playwright_timeout_ms,
        ) as article_fetcher:
            while current:
                page_file = page_filename_for_url(current, outdir)
                pages_progress.set_postfix_str(page_file.name)

                try:
                    soup = get_soup(session, current)
                except Exception as exc:
                    print(f"[allpages] fetch failed: {current} ({exc})", file=sys.stderr)
                    break

                nxt = next_page_url(soup, current)

                if page_file.exists() and not force:
                    print(f"[skip] {page_file.name} exists; skipping this page.", file=sys.stderr)
                    current = nxt
                    pages_done += 1
                    pages_progress.update(1)
                    if max_pages and pages_done >= max_pages:
                        break
                    continue

                urls = list_entry_urls_from_allpages(soup, current)
                if max_articles_per_page:
                    urls = urls[:max_articles_per_page]

                print(f"[page] {current}")
                print(f"[page] writing -> {page_file} ({len(urls)} articles)")

                written = 0
                with page_file.open("w", encoding="utf-8") as fout:
                    for url in tqdm(urls, desc="articles", leave=False):
                        try:
                            html = article_fetcher.fetch_html(url)
                            if reason := blocked_response_reason(html):
                                print(
                                    f"[warn] blocked article fetch {url}: {reason}; skipping record",
                                    file=sys.stderr,
                                )
                                continue
                            html_path = article_html_path(url, html_dir)
                            html_path.write_text(html, encoding="utf-8")

                            record = parse_article_html(url, html)
                            record["html_path"] = str(html_path)
                            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                            fout.flush()
                            written += 1
                        except Exception as exc:
                            print(f"[warn] parse failed {url}: {exc}", file=sys.stderr)
                        time.sleep(delay + random.random() * 0.3)

                print(f"[done] {page_file.name}: wrote {written} records")

                pages_done += 1
                pages_progress.update(1)
                if max_pages and pages_done >= max_pages:
                    break

                if nxt and nxt != current:
                    current = nxt
                    time.sleep(delay)
                else:
                    break
    finally:
        pages_progress.close()

    print(f"[done] scraped {pages_done} AllPages screens into {outdir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--start",
        required=True,
        help="Starting Special:AllPages URL (must include ?from=... if resuming mid-stream)",
    )
    parser.add_argument(
        "--outdir",
        default="data/adb_pages",
        help="Directory to write per-page JSONL files",
    )
    parser.add_argument(
        "--html-dir",
        default="data/adb_html",
        help="Directory to write raw article HTML files",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=1.0,
        help="Seconds between requests",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=0,
        help="Stop after N AllPages screens (0 = no limit)",
    )
    parser.add_argument(
        "--max-articles-per-page",
        type=int,
        default=0,
        help="Cap articles per page (0 = all)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing JSONL batches instead of skipping them",
    )
    parser.add_argument(
        "--no-playwright",
        action="store_true",
        help="Use requests for article pages instead of Playwright",
    )
    parser.add_argument(
        "--headed",
        action="store_true",
        help="Launch Playwright browser in headed mode",
    )
    parser.add_argument(
        "--playwright-timeout-ms",
        type=int,
        default=45000,
        help="Playwright timeout for article navigation and waits",
    )
    args = parser.parse_args()

    crawl(
        start_url=args.start,
        outdir=Path(args.outdir),
        html_dir=Path(args.html_dir),
        delay=args.delay,
        max_pages=args.max_pages,
        max_articles_per_page=args.max_articles_per_page,
        force=args.force,
        use_playwright=not args.no_playwright,
        playwright_headless=not args.headed,
        playwright_timeout_ms=args.playwright_timeout_ms,
    )


if __name__ == "__main__":
    main()
