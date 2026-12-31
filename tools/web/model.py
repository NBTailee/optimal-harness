from datetime import datetime
import re
from hashlib import sha256


def format_date(date_string: str | None) -> str | None:
    # Many results have no date; unknown formats are passed through unchanged.
    # Tavily: RFC date, Exa: ISO timestamp, Serper: "Oct 27, 2026" or "3 days ago".
    if not date_string:
        return None
    text = str(date_string)
    if re.match(r"\d{4}-\d{2}-\d{2}", text):
        return text[:10]
    for fmt in ("%a, %d %b %Y %H:%M:%S GMT", "%b %d, %Y"):
        try:
            return datetime.strptime(text, fmt).strftime("%Y-%m-%d")
        except ValueError:
            pass
    return text

def make_source_id(url: str) -> str:
    digest = sha256(url.encode("utf-8")).hexdigest()
    return "src_" + digest[:12]
