
import os
from functools import lru_cache

from tools.web.providers.base import ExtractionProvider
from tools.web.providers.tavily import TavilyProvider
from tools.web.providers.exa import ExaProvider
from tools.web.providers.serper import SerperProvider

PROVIDER_CLASSES = {
    "tavily": TavilyProvider,
    "exa": ExaProvider,
    "serper": SerperProvider,
}


@lru_cache(maxsize=1)
def get_search_providers() -> dict:
    """Configured providers in priority order; ones without a key are skipped."""
    providers = {}
    names = os.getenv("WEB_SEARCH_PROVIDERS", "tavily,exa,serper").split(",")

    for name in (n.strip().lower() for n in names):
        provider_class = PROVIDER_CLASSES.get(name)
        if not provider_class:
            continue
        try:
            providers[name] = provider_class()
        except Exception as exc:
            print(f"[web] Provider {name} unavailable: {exc}")

    return providers


def get_extraction_providers() -> dict:
    return {
        name: provider
        for name, provider in get_search_providers().items()
        if isinstance(provider, ExtractionProvider)
    }
