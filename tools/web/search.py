from urllib.parse import urlsplit

from tools.web.model import format_date, make_source_id
from tools.web.providers import get_search_providers
from tools.web.router import WebRouter
from tools.web.utils.deduplication import deduplicate_results
from tools.web.utils.normalization import to_json


from datetime import date
from typing import Optional

MAX_SNIPPET_CHARS = 800  # snippets are leads; use web_extract for the full page


def web_search(
    query: str,
    max_results: int = 5,
    search_depth: str = "basic",
    topic: str = "general",
    time_range: Optional[str] = None,
    include_domains: Optional[list[str]] = None,
    exclude_domains: Optional[list[str]] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    strategy: str = "fallback",
) -> str:

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Search query cannot be empty")

    if len(query) > 400:
        raise ValueError("Search query cannot exceed 400 characters")

    if not isinstance(max_results, int) or isinstance(max_results, bool):
        raise ValueError("max_results must be an integer")

    if not 1 <= max_results <= 20:
        raise ValueError("max_results must be between 1 and 20")

    if search_depth not in {
        "basic", "advanced", "fast", "ultra-fast"
    }:
        raise ValueError("Invalid search_depth")

    if topic not in {"general", "news", "finance"}:
        raise ValueError("Invalid topic")

    if time_range not in {None, "day", "week", "month", "year"}:
        raise ValueError("Invalid time_range")

    def validate_date(value: Optional[str], field_name: str):
        if value is None:
            return None

        if not isinstance(value, str):
            raise ValueError(
                f"{field_name} must be a string in YYYY-MM-DD format"
            )

        try:
            parsed_date = date.fromisoformat(value)
        except ValueError:
            raise ValueError(
                f"{field_name} must be a valid date in YYYY-MM-DD format"
            )

        if parsed_date.isoformat() != value:
            raise ValueError(
                f"{field_name} must use YYYY-MM-DD format"
            )

        return parsed_date

    parsed_start = validate_date(start_date, "start_date")
    parsed_end = validate_date(end_date, "end_date")

    if parsed_start and parsed_end:
        if parsed_start > parsed_end:
            raise ValueError(
                "start_date cannot be later than end_date"
            )

    if time_range is not None and (
        start_date is not None or end_date is not None
    ):
        raise ValueError(
            "Use either time_range or start_date/end_date, not both"
        )

    try:
        out = WebRouter(get_search_providers()).search(
            query=query.strip(),
            strategy=strategy,
            max_results=max_results,
            search_depth=search_depth,
            topic=topic,
            time_range=time_range,
            include_domains=include_domains,
            exclude_domains=exclude_domains,
            start_date=start_date,
            end_date=end_date,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Web search failed: {type(exc).__name__}: {str(exc)[:300]}"
        ) from exc

    if not out["providers_succeeded"]:
        raise RuntimeError(f"Web search failed: {out['provider_errors']}")

    for item in out["results"]:
        item["source_id"] = make_source_id(item["url"])
        item["domain"] = (urlsplit(item["url"]).hostname or "").lower().removeprefix("www.")
        item["published_date"] = format_date(item["published_date"])
        if len(item["snippet"]) > MAX_SNIPPET_CHARS:
            item["snippet"] = item["snippet"][:MAX_SNIPPET_CHARS] + " [...]"

    # The router merges identical URLs; this also merges the same page under different URLs.
    unique = deduplicate_results(out["results"])
    out["duplicates_removed"] = len(out["results"]) - len(unique)
    out["results"] = unique
    out["total_results"] = len(unique)
    return to_json(out)
