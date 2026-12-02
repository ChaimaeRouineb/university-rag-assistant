"""Scrapy spider that collects pages from one website into JSONL for ``load_jsonl``.

Usage (requires ``pip install scrapy``)::

    scrapy runspider src/uniassist/ingest/crawler.py \
        -a start_url=https://www.example-university.fr -o data/raw/pages.jsonl

Respect the site's robots.txt and terms of use. The spider stays on the start domain,
throttles itself and stores HTML; cleaning happens at ingestion time.
"""

from __future__ import annotations

from urllib.parse import urlparse

try:
    import scrapy
except ImportError:  # pragma: no cover - optional dependency
    scrapy = None

SKIP_EXTENSIONS = (".pdf", ".jpg", ".jpeg", ".png", ".gif", ".zip", ".doc", ".docx", ".xls", ".xlsx")


if scrapy is not None:

    class UniversitySpider(scrapy.Spider):
        name = "university"
        custom_settings = {
            "ROBOTSTXT_OBEY": True,
            "AUTOTHROTTLE_ENABLED": True,
            "DOWNLOAD_DELAY": 0.5,
            "CLOSESPIDER_PAGECOUNT": 3000,
            "USER_AGENT": "uniassist-research-crawler (+contact: set your email here)",
        }

        def __init__(self, start_url: str, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.start_urls = [start_url]
            self.allowed_domains = [urlparse(start_url).netloc]

        def parse(self, response):
            if "text/html" not in response.headers.get("Content-Type", b"").decode():
                return
            yield {
                "url": response.url,
                "title": response.css("title::text").get(default="").strip(),
                "html": response.text,
            }
            for href in response.css("a::attr(href)").getall():
                if not href.lower().endswith(SKIP_EXTENSIONS):
                    yield response.follow(href, callback=self.parse)
