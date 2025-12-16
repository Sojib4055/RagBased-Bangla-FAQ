import re

_WS_RE = re.compile(r"\s+", re.UNICODE)

def normalize_bn(text: str) -> str:
    """Light normalization for Bangla + mixed text."""
    if text is None:
        return ""
    text = str(text).strip()
    text = _WS_RE.sub(" ", text)
    return text
