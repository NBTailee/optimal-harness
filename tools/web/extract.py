
from typing import Literal

from tools.web.providers import get_extraction_providers
from tools.web.utils.validation import validate_url
from tools.web.utils.normalization import (
    normalize_extract_response,
    to_json,
)

MAX_CONTENT_CHARS = 10000  # per page, keeps tool results small


def web_extract(
    urls: list[str],
    query: str = None,
    extract_depth: Literal["basic", "advanced"] = "basic",
) -> str:

    if not isinstance(urls, list) or not urls:
        raise ValueError("Provide at least one URL")

    if len(urls) > 5:
        raise ValueError("Maximum 5 URLs per request")

    if extract_depth not in ("basic", "advanced"):
        raise ValueError("extract_depth must be 'basic' or 'advanced'")

    validated_urls = list(dict.fromkeys(
        validate_url(url) for url in urls
    ))

    if query is not None:
        if not isinstance(query, str) or not query.strip() or len(query) > 400:
            raise ValueError("Invalid extraction query")

    providers = get_extraction_providers()
    if not providers:
        raise RuntimeError("Web extraction failed: no extraction provider configured")

    # Each provider gets only the URLs the previous ones could not fetch.
    results, pending, errors = [], validated_urls, {}
    for name, provider in providers.items():
        if not pending:
            break
        try:
            response = provider.extract(
                urls=pending,
                extract_depth=extract_depth,
                format="markdown",
                query=query,
            )
        except Exception as exc:
            for url in pending:
                errors.setdefault(url, []).append(
                    f"{name}: {type(exc).__name__}: {str(exc)[:200]}")
            continue
        for item in response.get("results", []):
            if item.get("raw_content"):
                results.append({**item, "provider": name})
        done = {item["url"] for item in results}
        for failed in response.get("failed_results", []):
            errors.setdefault(failed.get("url"), []).append(f"{name}: {failed.get('error')}")
        pending = [url for url in pending if url not in done]

    normalized = normalize_extract_response({
        "results": results,
        "failed_results": [
            # Every provider's reason, so one misleading error is not the only clue.
            {"url": url, "error": "; ".join(errors.get(url, ["no content returned"]))}
            for url in pending
        ],
    })

    for item in normalized["results"]:
        if len(item["content"]) > MAX_CONTENT_CHARS:
            item["content"] = item["content"][:MAX_CONTENT_CHARS] + \
                "\n[... truncated; pass a query to get the relevant part]"

    return to_json(normalized)
