
import os

from tavily import TavilyClient

from tools.web.providers.base import WebSearchProvider


class TavilyProvider(WebSearchProvider):

    name = "tavily"

    def __init__(self):
        api_key = os.getenv("TAVILY_API_KEY")

        if not api_key:
            raise RuntimeError(
                "TAVILY_API_KEY environment variable is missing"
            )

        self.client = TavilyClient(api_key=api_key)

    def search(self, query: str, **kwargs) -> dict:
        return self.client.search(
            query=query,
            timeout=30,
            include_published_date=True,
            **kwargs
        )

    def extract(self, urls: list[str], **kwargs) -> dict:
        return self.client.extract(
            urls=urls,
            timeout=30,
            **kwargs
        )
