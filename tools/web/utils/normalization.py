
import json

from urllib.parse import urlsplit

from tools.web.model import (
    make_source_id,
)

from tools.web.utils.deduplication import (
    deduplicate_results,
)


def normalize_extract_response(
    response: dict,
) -> dict:

    records = []

    for item in response.get("results", []):

        url = item.get("url")
        content = item.get("raw_content") or ""

        if not url:
            continue

        records.append({
            "source_id": make_source_id(url),
            "url": url,
            "domain": (
                urlsplit(url).hostname or ""
            ).lower().removeprefix("www."),
            "content": content,
            "title": item.get("title") or "",
            "snippet": "",
            "provider": item.get("provider"),
        })

    unique_results = deduplicate_results(records)

    return {
        "total_results": len(unique_results),
        "original_results": len(records),
        "duplicates_removed": len(records) - len(unique_results),
        "results": unique_results,
        "failed_results": response.get("failed_results", []),
    }


def to_json(data: dict) -> str:
    return json.dumps(
        data,
        ensure_ascii=False,
        indent=2,
    )
