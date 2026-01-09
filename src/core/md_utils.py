import io
import re
# import tempfile
from pathlib import Path
from textwrap import dedent

import mammoth
import pymupdf
import pymupdf4llm
from html2text import HTML2Text
from loguru import logger
from pymupdf import Pixmap



def is_url(text: str) -> bool:
    return re.match(r"^https?:\/\/[\da-z\.-]+\.[a-z]{2,}([\/\w \.-]*)*\/?$", text) is not None


def extract_text_from_image(file: str | Path, min_len: int = 2) -> str:
    pmap = Pixmap(str(file))
    doc = pymupdf.open("pdf", pmap.pdfocr_tobytes())
    res = "".join([page.get_text() for page in doc.pages()])
    return res if len(res) > min_len else ""


def replace_image_tags(md: str, image_folder: str) -> str:
    def replace_tag(match):
        full_image_path = Path(image_folder) / match.group(1)
        return extract_text_from_image(full_image_path)

    return re.sub(r"!\[\]\((.*?)\)", replace_tag, md)


def remove_links_from_md(md: str) -> str:
    md = re.sub(r"!?\[([^\]]+)\]\([^\)]+\)", r"\1", md)
    md = re.sub(r"!?\[([^\]]+)\]\[[^\]]+\]", r"\1", md)
    md = re.sub(r"^\[[^\]]+\]:\s*http[s]?://\S+\s*$", "", md, flags=re.MULTILINE)
    md = re.sub(r"!?\[]\([^\)]+\)", "", md)
    return md


def remove_sponsor_related_words(text: str) -> str:
    sponsor_patterns = [r"\bsponsor(s|ed|ing)?\b", r"\bsponsorship(s)?\b", r"\badvertis(e|ing|ement)(s)?\b"]
    for pattern in sponsor_patterns:
        text = re.sub(pattern, "", text, flags=re.IGNORECASE)
    return text


def url_body_to_md(body: str) -> str:
    h2t = HTML2Text(bodywidth=5000)
    h2t.ignore_links = True
    h2t.mark_code = True
    h2t.ignore_images = True
    res = h2t.handle(body)

    def _f(m):
        return f"```\n{dedent(m.group(1))}\n```"

    return re.sub(r"\[code]\s*\n(.*?)\n\[/code]", _f, res or "", flags=re.DOTALL).strip()


def docx_to_md(filepath: str | Path | None = None, content: bytes | None = None) -> str:
    html = ""
    if filepath is not None:
        try:
            with Path(filepath).open("rb") as docx_file:
                html = mammoth.convert_to_html(docx_file).value
        except Exception:
            logger.exception(f"Could not convert {filepath} to html.")
    elif content is not None:
        try:
            html = mammoth.convert_to_html(io.BytesIO(content)).value
        except Exception:
            logger.exception("Could not read content")
    else:
        raise ValueError("Either filepath or content must be provided, both cannot be None")
    md = html
    if html:
        try:
            md = url_body_to_md(body=html)
        except Exception:
            logger.exception(f"Could not convert {filepath} to markdown.")
    return md


def pdf_to_md(filepath: str | Path | pymupdf.Document | None = None, content: bytes | None = None) -> str:
    if filepath is not None:
        if isinstance(filepath, Path):
            filepath = str(filepath)
        # with tempfile.TemporaryDirectory() as image_folder:
        md = pymupdf4llm.to_markdown(
            doc=filepath, write_images=False, table_strategy="lines", show_progress=False
        ) # image_path=image_folder,
            # md = replace_image_tags(md, image_folder)
        return md
    elif content is not None:
        pydoc = pymupdf.open(stream=content)
        # with tempfile.TemporaryDirectory() as image_folder:
        md = pymupdf4llm.to_markdown(
            doc=pydoc, write_images=False, table_strategy="lines", show_progress=False
        ) # image_path=image_folder,
            # md = replace_image_tags(md, image_folder)
        return md
    else:
        raise ValueError("Either filepath or content must be provided. Both cannot be None.")