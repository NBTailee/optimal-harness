
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any
from urllib.parse import urlsplit

from tools.web.utils.deduplication import canonicalize_url


class WebRouter:
    """
    Routes web searches across multiple providers.

    Strategies:
        - parallel: search all providers and merge with RRF
        - fallback: try providers in order until one returns results
        - single: search only the first selected provider
    """

    VALID_STRATEGIES = {"parallel", "fallback", "single"}
    RRF_K = 60

    def __init__(self, providers: dict[str, Any]):
        if not isinstance(providers, dict) or not providers:
            raise ValueError("At least one search provider is required")

        self.providers = providers

    def search(
        self,
        query: str,
        providers: list[str] | None = None,
        strategy: str = "parallel",
        max_results: int = 5,
        **kwargs,
    ) -> dict:
        self._validate_search(query, strategy, max_results)

        selected = self._select_providers(providers)

        if strategy == "single":
            selected = selected[:1]
            responses, errors = self._search_sequential(
                query, selected, max_results=max_results, **kwargs
            )
        elif strategy == "fallback":
            responses, errors = self._search_fallback(
                query, selected, max_results=max_results, **kwargs
            )
        else:
            responses, errors = self._search_parallel(
                query, selected, max_results=max_results, **kwargs
            )

        merged = self._merge_results(responses)

        return {
            "query": query,
            "strategy": strategy,
            # Only providers actually called; fallback stops at the first with results.
            "providers_requested": [
                name for name, _ in selected if name in responses or name in errors
            ],
            "providers_succeeded": list(responses.keys()),
            "provider_errors": errors,
            "total_results": min(len(merged), max_results),
            "results": merged[:max_results],
        }

    def _validate_search(
        self,
        query: str,
        strategy: str,
        max_results: int,
    ) -> None:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")

        if strategy not in self.VALID_STRATEGIES:
            raise ValueError(
                f"strategy must be one of {sorted(self.VALID_STRATEGIES)}"
            )

        if (
            not isinstance(max_results, int)
            or isinstance(max_results, bool)
            or not 1 <= max_results <= 20
        ):
            raise ValueError("max_results must be an integer between 1 and 20")

    def _select_providers(
        self,
        provider_names: list[str] | None,
    ) -> list[tuple[str, Any]]:
        if provider_names is None:
            names = list(self.providers.keys())
        else:
            if not isinstance(provider_names, list) or not provider_names:
                raise ValueError("providers must be a non-empty list")

            # Preserve requested order while removing duplicate names.
            names = list(dict.fromkeys(provider_names))

        unknown = [name for name in names if name not in self.providers]
        if unknown:
            raise ValueError(f"Unknown providers: {unknown}")

        return [(name, self.providers[name]) for name in names]

    def _call_provider(
        self,
        name: str,
        provider: Any,
        query: str,
        **kwargs,
    ) -> dict:
        response = provider.search(query=query, **kwargs)

        if not isinstance(response, dict):
            raise TypeError(
                f"Provider '{name}' returned {type(response).__name__}, "
                "expected dict"
            )

        raw_results = response.get("results", [])
        if not isinstance(raw_results, list):
            raise TypeError(
                f"Provider '{name}' returned an invalid results field"
            )

        normalized = []
        for position, item in enumerate(raw_results, start=1):
            if not isinstance(item, dict):
                continue

            result = self._normalize_result(item, name, position)
            if result:
                normalized.append(result)

        return {
            "results": normalized,
            "response_time": response.get("response_time"),
        }

    def _normalize_result(
        self,
        item: dict,
        provider_name: str,
        position: int,
    ) -> dict | None:
        url = item.get("url") or item.get("link")
        if not isinstance(url, str) or not url.strip():
            return None

        url = url.strip()

        try:
            canonical_url = canonicalize_url(url)
        except Exception:
            canonical_url = url

        title = item.get("title") or ""

        snippet = (
            item.get("snippet")
            or item.get("content")
            or item.get("raw_content")
            or ""
        )

        highlights = item.get("highlights")
        if not snippet and isinstance(highlights, list):
            snippet = " ".join(
                str(value) for value in highlights if value
            )

        published_date = (
            item.get("published_date")
            or item.get("publishedDate")
            or item.get("date")
        )

        return {
            "url": url,
            "canonical_url": canonical_url,
            "title": str(title),
            "snippet": str(snippet),
            "published_date": published_date,
            "provider": provider_name,
            "provider_rank": position,
            "provider_score": item.get("score"),
        }

    def _search_sequential(
        self,
        query: str,
        selected: list[tuple[str, Any]],
        **kwargs,
    ) -> tuple[dict, dict]:
        responses = {}
        errors = {}

        if not selected:
            return responses, errors

        name, provider = selected[0]

        try:
            responses[name] = self._call_provider(
                name, provider, query, **kwargs
            )
        except Exception as exc:
            errors[name] = self._format_error(exc)

        return responses, errors

    def _search_fallback(
        self,
        query: str,
        selected: list[tuple[str, Any]],
        **kwargs,
    ) -> tuple[dict, dict]:
        responses = {}
        errors = {}

        for name, provider in selected:
            try:
                response = self._call_provider(
                    name, provider, query, **kwargs
                )
                responses[name] = response

                # Continue to the next provider if this one returned no
                # usable results.
                if response["results"]:
                    break

            except Exception as exc:
                errors[name] = self._format_error(exc)

        return responses, errors

    def _search_parallel(
        self,
        query: str,
        selected: list[tuple[str, Any]],
        **kwargs,
    ) -> tuple[dict, dict]:
        responses = {}
        errors = {}

        if not selected:
            return responses, errors

        max_workers = min(len(selected), 5)

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    self._call_provider,
                    name,
                    provider,
                    query,
                    **kwargs,
                ): name
                for name, provider in selected
            }

            for future in as_completed(futures):
                name = futures[future]

                try:
                    responses[name] = future.result()
                except Exception as exc:
                    errors[name] = self._format_error(exc)

        # Restore configured provider order. This makes tie-breaking
        # deterministic even though requests complete in different orders.
        ordered_responses = {
            name: responses[name]
            for name, _ in selected
            if name in responses
        }

        return ordered_responses, errors

    def _merge_results(self, responses: dict) -> list[dict]:
        """
        Merge results by canonical URL and rank them using Reciprocal
        Rank Fusion:

            RRF(document) = sum(1 / (k + rank))

        A document appearing near the top in several providers receives
        a higher aggregate score.
        """
        merged: dict[str, dict] = {}

        for provider_name, response in responses.items():
            for result in response["results"]:
                key = result["canonical_url"]
                rank = result["provider_rank"]
                rrf_score = 1.0 / (self.RRF_K + rank)

                if key not in merged:
                    merged[key] = {
                        **result,
                        "providers": [provider_name],
                        "provider_ranks": {
                            provider_name: rank,
                        },
                        "alternate_urls": [],
                        "aggregated_score": rrf_score,
                    }
                    continue

                existing = merged[key]
                existing["aggregated_score"] += rrf_score

                if provider_name not in existing["providers"]:
                    existing["providers"].append(provider_name)

                existing["provider_ranks"][provider_name] = rank

                if (
                    result["url"] != existing["url"]
                    and result["url"] not in existing["alternate_urls"]
                ):
                    existing["alternate_urls"].append(result["url"])

                # Fill missing metadata from other providers.
                for field in ("title", "snippet", "published_date"):
                    if not existing.get(field) and result.get(field):
                        existing[field] = result[field]

        results = list(merged.values())

        # Ties keep provider priority order (stable sort), not URL alphabet.
        results.sort(
            key=lambda item: (-item["aggregated_score"], item["provider_rank"])
        )

        # Remove internal merge fields from the public result.
        for result in results:
            for field in ("canonical_url", "provider", "provider_rank", "provider_score"):
                result.pop(field, None)
            result["aggregated_score"] = round(result["aggregated_score"], 4)

        return results

    @staticmethod
    def _format_error(exc: Exception) -> dict:
        return {
            "type": type(exc).__name__,
            "message": str(exc)[:300],
        }
