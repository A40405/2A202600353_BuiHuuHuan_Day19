"""Crawl a small real web corpus for Lab Day 19.

The crawler uses Wikipedia's public REST summary endpoint and writes structured
JSONL plus a plain-text export. It is intentionally small and source-attributed
so the lab output is reproducible and easy to inspect.
"""

from __future__ import annotations

import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

from src.utils import config


TOPICS = [
    "OpenAI",
    "Microsoft",
    "Google",
    "DeepMind",
    "Anthropic",
    "Amazon_(company)",
    "Meta_Platforms",
    "Apple_Inc.",
    "Nvidia",
    "Tesla,_Inc.",
    "SpaceX",
    "GitHub",
    "LinkedIn",
    "YouTube",
    "Instagram",
    "WhatsApp",
]


def fetch_summary(topic: str) -> dict:
    """Fetch one Wikipedia page summary as JSON."""

    encoded = urllib.parse.quote(topic, safe="")
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{encoded}"
    request = urllib.request.Request(url, headers={"User-Agent": "Lab19GraphRAG/1.0"})
    with urllib.request.urlopen(request, timeout=20) as response:
        return json.loads(response.read().decode("utf-8"))


def crawl(output_jsonl: Path, output_txt: Path) -> list[dict]:
    """Fetch all configured topics and write JSONL/TXT corpus files."""

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    for index, topic in enumerate(TOPICS, start=1):
        try:
            data = fetch_summary(topic)
            text = str(data.get("extract", "")).strip()
            if not text:
                continue
            title = str(data.get("title", topic)).strip()
            source_url = data.get("content_urls", {}).get("desktop", {}).get("page", "")
            records.append(
                {
                    "id": f"web{index:03d}",
                    "company": title,
                    "topic": "wikipedia_summary",
                    "text": text,
                    "source_url": source_url,
                    "relations": [],
                    "difficulty": "real-web",
                }
            )
            print(f"Fetched {title}: {source_url}")
            time.sleep(0.2)
        except Exception as exc:
            print(f"[WARNING] Failed to fetch {topic}: {exc}")

    with output_jsonl.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
    with output_txt.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(f"{record['company']} - Source: {record['source_url']}\n{record['text']}\n\n")
    return records


def main() -> None:
    """Run the web corpus crawler."""

    output_jsonl = config.DATA_DIR / "web_tech_company_corpus.jsonl"
    output_txt = config.DATA_DIR / "web_tech_company_corpus.txt"
    records = crawl(output_jsonl, output_txt)
    print(f"Wrote {len(records)} records to {output_jsonl}")
    print(f"Wrote plain-text export to {output_txt}")


if __name__ == "__main__":
    main()
