import io
import re

from pypdf import PdfReader
from pypdf.errors import PdfReadError


class ProcessingError(Exception):
    """User-facing reason a document could not be processed."""


def _clean(t: str) -> str:
    t = re.sub(r"[ \t\r\f\v]+", " ", t or "")
    t = re.sub(r"(?<![.!?:])\n(?!\n)", " ", t)       # re-join lines broken by PDF layout
    return re.sub(r"\n{3,}", "\n\n", t).strip()


def extract_pages(data: bytes, max_pages: int, on_progress=None) -> list[str]:
    try:
        r = PdfReader(io.BytesIO(data))
        if r.is_encrypted and not r.decrypt(""):
            raise ProcessingError("The PDF is password-protected. Remove the password and upload it again.")
        n = len(r.pages)
    except ProcessingError:
        raise
    except Exception:
        raise ProcessingError("The file could not be read as a PDF (it may be corrupt).") from None
    if n == 0:
        raise ProcessingError("The PDF has no pages.")
    if n > max_pages:
        raise ProcessingError(f"The PDF has {n} pages; the limit is {max_pages}.")
    out = []
    for i, p in enumerate(r.pages):
        try:
            out.append(_clean(p.extract_text() or ""))
        except Exception:
            out.append("")                               # an unreadable page stays empty; it is reported, not invented
        if on_progress and i % 10 == 0:
            on_progress(i / n)
    if sum(len(t) for t in out) < 30:
        raise ProcessingError("No extractable text was found. This looks like a scanned or image-only PDF; OCR is not enabled.")
    return out


def chunk_page(text: str, max_chars=1000, overlap=150) -> list[str]:
    """Sentence-aware chunks that never cross a page boundary (so page citations stay exact)."""
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n{2,}", text.strip()) if s.strip()]
    chunks, cur = [], ""
    for s in sents:
        while len(s) > max_chars:
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(s[:max_chars])
            s = s[max_chars - overlap:]
        if cur and len(cur) + 1 + len(s) > max_chars:
            chunks.append(cur)
            tail = cur[-overlap:] if overlap else ""
            cur = ((tail.split(" ", 1)[-1] + " ") if " " in tail else "") + s
        else:
            cur = (cur + " " + s).strip()
    if cur:
        chunks.append(cur)
    return chunks
