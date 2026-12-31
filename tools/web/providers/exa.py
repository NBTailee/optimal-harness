
import os
from datetime import datetime, timedelta, timezone
import httpx

from tools.web.providers.base import WebSearchProvider


class ExaProvider(WebSearchProvider):

    name = "exa"
    BASE_URL = "https://api.exa.ai"

    def __init__(self):
        self.api_key = os.getenv("EXA_API_KEY")

        if not self.api_key:
            raise RuntimeError("EXA_API_KEY is missing")

        self.headers = {
            "x-api-key": self.api_key,
            "Content-Type": "application/json",
        }

    def search(self, query: str, **kwargs) -> dict:

        payload = {
            "query": query,
            "type": "auto",
            "numResults": kwargs.get("max_results", 5),
            "contents": {
                "highlights": True,
            },
        }

        if kwargs.get("time_range"):
            days = {"day": 1, "week": 7, "month": 30, "year": 365}[kwargs["time_range"]]
            since = datetime.now(timezone.utc) - timedelta(days=days)
            payload["startPublishedDate"] = since.strftime("%Y-%m-%dT%H:%M:%S.000Z")

        if kwargs.get("start_date"):
            payload["startPublishedDate"] = (
                f"{kwargs['start_date']}T00:00:00.000Z"
            )

        if kwargs.get("end_date"):
            payload["endPublishedDate"] = (
                f"{kwargs['end_date']}T23:59:59.999Z"
            )

        if kwargs.get("include_domains"):
            payload["includeDomains"] = kwargs["include_domains"]

        if kwargs.get("exclude_domains"):
            payload["excludeDomains"] = kwargs["exclude_domains"]

        response = httpx.post(
            f"{self.BASE_URL}/search",
            headers=self.headers,
            json=payload,
            timeout=30,
        )

        response.raise_for_status()

        return response.json()

    def extract(self, urls: list[str], **kwargs) -> dict:

        payload = {
            "urls": urls,
            "text": True,
        }

        query = kwargs.get("query")

        if query:
            payload["highlights"] = {
                "query": query,
            }

        if kwargs.get("links"):
            payload["extras"] = {"links": int(kwargs["links"])}  # used by web_browse

        response = httpx.post(
            f"{self.BASE_URL}/contents",
            headers=self.headers,
            json=payload,
            timeout=60,
        )

        response.raise_for_status()
        data = response.json()

        # Same shape as Tavily: page text in raw_content, failures in failed_results.
        return {
            "results": [
                {"url": r.get("url") or r.get("id"), "title": r.get("title"),
                 "raw_content": r.get("text") or "",
                 "links": (r.get("extras") or {}).get("links") or []}
                for r in data.get("results", [])
            ],
            "failed_results": [
                {"url": st.get("id"), "error": str(st.get("error"))}
                for st in data.get("statuses", [])
                if st.get("status") != "success"
            ],
        }
