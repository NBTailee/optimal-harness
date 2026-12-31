
import re
import html
import hashlib
import unicodedata

from difflib import SequenceMatcher
from urllib.parse import (
    urlsplit,
    urlunsplit,
    parse_qsl,
    urlencode,
)


# 1. URL normalization
TRACKING_PARAMS = {
    "fbclid",
    "gclid",
    "dclid",
    "msclkid",
    "ref",
    "ref_src",
    "source",
    "campaign",
}


def canonicalize_url(url: str) -> str:
    """
    Normalize URLs so tracking parameters, fragments,
    and insignificant formatting differences don't
    produce separate records.
    """

    if not url:
        return ""

    try:
        parsed = urlsplit(url.strip())

        scheme = parsed.scheme.lower()
        hostname = (parsed.hostname or "").lower().rstrip(".")

        if not scheme or not hostname:
            return url.strip()

        # Normalize www.
        if hostname.startswith("www."):
            hostname = hostname[4:]

        # Normalize default ports.
        port = parsed.port

        if port and not (
            (scheme == "https" and port == 443)
            or (scheme == "http" and port == 80)
        ):
            host = f"{hostname}:{port}"
        else:
            host = hostname

        # Remove common tracking parameters.
        query_params = []

        for key, value in parse_qsl(
            parsed.query,
            keep_blank_values=True,
        ):
            key_lower = key.lower()

            if key_lower.startswith("utm_"):
                continue

            if key_lower in TRACKING_PARAMS:
                continue

            query_params.append((key, value))

        # Sort query parameters for consistent URLs.
        query_params.sort()

        query = urlencode(query_params, doseq=True)

        # Normalize trailing slash.
        path = parsed.path.rstrip("/") or "/"

        # Remove fragment.
        return urlunsplit((
            scheme,
            host,
            path,
            query,
            "",
        ))

    except (ValueError, TypeError):
        return url.strip()


# 2. Text normalization

def normalize_text(text: str) -> str:
    """
    Normalize text for comparison.
    """

    if not text:
        return ""

    text = html.unescape(str(text))
    text = unicodedata.normalize("NFKC", text)
    text = text.casefold()

    # Normalize whitespace.
    text = re.sub(r"\s+", " ", text)

    # Remove punctuation and symbols.
    text = "".join(
        char if char.isalnum() or char.isspace() else " "
        for char in text
    )

    # Collapse whitespace again.
    return " ".join(text.split())


# 3. Fingerprints

def fingerprint(text: str) -> str:
    """
    Generate a deterministic content fingerprint.
    """

    normalized = normalize_text(text)

    if not normalized:
        return ""

    return hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()


# 4. Similarity

def text_similarity(a: str, b: str) -> float:
    """
    Hybrid similarity using:
    - Sequence similarity
    - Token overlap
    """

    a = normalize_text(a)
    b = normalize_text(b)

    if not a or not b:
        return 0.0

    if a == b:
        return 1.0

    sequence_score = SequenceMatcher(
        None,
        a,
        b,
    ).ratio()

    tokens_a = set(a.split())
    tokens_b = set(b.split())

    union = tokens_a | tokens_b

    token_score = (
        len(tokens_a & tokens_b) / len(union)
        if union else 0.0
    )

    return (
        0.65 * sequence_score
        + 0.35 * token_score
    )


# 5. Duplicate detection

def is_duplicate(
    current: dict,
    existing: dict,
) -> tuple[bool, str]:
    """
    Compare two search records using multiple signals.

    Returns:
        (is_duplicate, reason)
    """

    current_url = canonicalize_url(
        current.get("url", "")
    )

    existing_url = canonicalize_url(
        existing.get("url", "")
    )

    # Signal 1: Exact canonical URL.
    if current_url and current_url == existing_url:
        return True, "canonical_url"

    current_title = normalize_text(
        current.get("title", "")
    )

    existing_title = normalize_text(
        existing.get("title", "")
    )

    current_snippet = normalize_text(
        current.get("snippet", "")
    )

    existing_snippet = normalize_text(
        existing.get("snippet", "")
    )

    # Signal 2: Exact content fingerprint.
    current_content = current.get("content", "")
    existing_content = existing.get("content", "")

    current_hash = fingerprint(current_content)
    existing_hash = fingerprint(existing_content)

    if (
        current_hash
        and current_hash == existing_hash
        and len(normalize_text(current_content)) >= 80
    ):
        return True, "exact_content"

    # Signal 3: Exact snippet fingerprint.
    if (
        current_snippet
        and current_snippet == existing_snippet
        and len(current_snippet) >= 100
    ):
        return True, "exact_snippet"

    # Don't fuzzy-match records without meaningful titles.
    if not current_title or not existing_title:
        return False, ""

    title_score = text_similarity(
        current_title,
        existing_title,
    )

    snippet_score = text_similarity(
        current_snippet,
        existing_snippet,
    )

    current_domain = current.get("domain", "")
    existing_domain = existing.get("domain", "")

    same_domain = (
        current_domain
        and current_domain == existing_domain
    )

    # Signal 4: Same title on the same domain.
    if current_title == existing_title and same_domain:
        return True, "exact_title_same_domain"

    # Signal 5: Same title across domains,
    # but require supporting snippet similarity.
    if (
        current_title == existing_title
        and snippet_score >= 0.65
    ):
        return True, "exact_title_similar_snippet"

    # Signal 6: Very similar title + similar snippet.
    if title_score >= 0.94 and snippet_score >= 0.78:
        return True, "fuzzy_title_and_snippet"

    # Signal 7: Very similar title on same domain.
    if same_domain and title_score >= 0.97:
        return True, "fuzzy_title_same_domain"

    # Signal 8: Nearly identical snippet and
    # reasonably similar title.
    if snippet_score >= 0.94 and title_score >= 0.75:
        return True, "fuzzy_snippet_and_title"

    return False, ""


# 6. Representative selection

def quality_score(item: dict) -> float:
    """
    Prefer the best representative record.

    Relevance score is combined with content completeness.
    """

    relevance = item.get("score") or 0.0

    title_length = len(item.get("title") or "")
    snippet_length = len(item.get("snippet") or "")

    completeness = min(
        title_length / 100,
        1.0,
    ) * 0.2 + min(
        snippet_length / 500,
        1.0,
    ) * 0.3

    return float(relevance) + completeness


# 7. Deduplication pipeline

def deduplicate_results(
    records: list[dict],
) -> list[dict]:

    unique = []

    for record in records:

        duplicate_found = False

        for existing in unique:

            duplicated, reason = is_duplicate(
                record,
                existing,
            )

            if not duplicated:
                continue

            duplicate_found = True

            # Preserve alternate URLs.
            alternate_urls = existing.setdefault(
                "alternate_urls", []
            )

            url = record.get("url")

            if (
                url
                and url != existing.get("url")
                and url not in alternate_urls
            ):
                alternate_urls.append(url)

            # Preserve duplicate source metadata.
            duplicate_sources = existing.setdefault(
                "duplicate_sources", []
            )

            duplicate_sources.append({
                "url": url,
                "title": record.get("title"),
                "domain": record.get("domain"),
                "reason": reason,
            })

            # Keep the better representative.
            if quality_score(record) > quality_score(existing):

                old_url = existing.get("url")

                for field in (
                    "source_id",
                    "title",
                    "url",
                    "domain",
                    "snippet",
                    "score",
                    "published_date",
                ):
                    if record.get(field) is not None:
                        existing[field] = record[field]

                if old_url and old_url != existing.get("url"):
                    if old_url not in alternate_urls:
                        alternate_urls.append(old_url)

            break

        if not duplicate_found:
            unique.append(dict(record))

    return unique
