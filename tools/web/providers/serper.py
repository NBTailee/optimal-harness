
import os
import httpx

from tools.web.providers.base import SearchProvider


class SerperProvider(SearchProvider):

    name = "serper"
    BASE_URL = "https://google.serper.dev/search"

    def __init__(self):
        self.api_key = os.getenv("SERPER_API_KEY")

        if not self.api_key:
            raise RuntimeError("SERPER_API_KEY is missing")

        self.headers = {
            "X-API-KEY": self.api_key,
            "Content-Type": "application/json",
        }

    def search(self, query: str, **kwargs) -> dict:

        search_query = query

        if kwargs.get("start_date"):
            search_query += f" after:{kwargs['start_date']}"

        if kwargs.get("end_date"):
            search_query += f" before:{kwargs['end_date']}"

        if kwargs.get("include_domains"):
            domains = " OR ".join(
                f"site:{domain}"
                for domain in kwargs["include_domains"]
            )
            search_query += f" ({domains})"

        if kwargs.get("exclude_domains"):
            for domain in kwargs["exclude_domains"]:
                search_query += f" -site:{domain}"

        payload = {
            "q": search_query,
            "num": kwargs.get("max_results", 5),
        }

        if kwargs.get("time_range"):
            payload["tbs"] = f"qdr:{kwargs['time_range'][0]}"  # d, w, m, y

        response = httpx.post(
            self.BASE_URL,
            headers=self.headers,
            json=payload,
            timeout=30,
        )

        response.raise_for_status()

        # Serper puts web results under "organic"; the router reads "results".
        return {"results": response.json().get("organic", [])}
