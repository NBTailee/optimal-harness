from abc import ABC, abstractmethod


class SearchProvider(ABC):

    @abstractmethod
    def search(self, query: str, **kwargs) -> dict:
        raise NotImplementedError


class ExtractionProvider(ABC):

    @abstractmethod
    def extract(self, urls: list[str], **kwargs) -> dict:
        raise NotImplementedError


class WebSearchProvider(SearchProvider, ExtractionProvider):
    """Provider supporting both search and extraction."""
    pass
