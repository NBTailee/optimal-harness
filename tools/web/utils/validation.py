import ipaddress
from urllib.parse import urlsplit


def validate_url(url: str) -> str:

    if not isinstance(url, str) or len(url) > 2048:
        raise ValueError("Invalid URL length or type")

    parsed = urlsplit(url.strip())

    if parsed.scheme not in ("http", "https"):
        raise ValueError("Only HTTP and HTTPS URLs are allowed")

    if not parsed.hostname:
        raise ValueError("URL must contain a hostname")

    if parsed.username or parsed.password:
        raise ValueError("URLs containing credentials are forbidden")

    hostname = parsed.hostname.lower().rstrip(".")

    if hostname in {"localhost", "localhost.localdomain"}:
        raise ValueError("Localhost URLs are forbidden")

    if (
        hostname.endswith(".localhost")
        or hostname.endswith(".local")
        or hostname.endswith(".internal")
    ):
        raise ValueError("Private hostnames are forbidden")

    # Reject private/reserved IP literals.
    try:
        ip = ipaddress.ip_address(hostname)

        if not ip.is_global:
            raise ValueError("Private or reserved IP addresses are forbidden")

    except ValueError as exc:
        # A valid IP that is not global was already rejected.
        # Ordinary domain names are allowed.
        if "forbidden" in str(exc):
            raise

    return parsed.geturl()
