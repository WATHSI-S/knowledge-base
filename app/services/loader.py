import re
from pathlib import Path

import httpx
from bs4 import BeautifulSoup
from pypdf import PdfReader

from app.models.schemas import SourceType


class DocumentLoader:
    """统一文档加载接口，根据 source_type 分发到具体加载器。"""

    @staticmethod
    async def load(source_type: SourceType, source: str) -> tuple[str, str]:
        """
        返回 (title, full_text)。
        source: 对于 markdown/pdf 是文件路径，对于 url 是网址。
        """
        if source_type == SourceType.MARKDOWN:
            return _load_markdown(source)
        elif source_type == SourceType.PDF:
            return _load_pdf(source)
        elif source_type == SourceType.URL:
            return await _load_url(source)
        else:
            raise ValueError(f"Unsupported source type: {source_type}")


def _load_markdown(path: str) -> tuple[str, str]:
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    # 尝试取第一个 # 标题作为 title，否则用文件名
    match = re.search(r"^#\s+(.+)", text, re.MULTILINE)
    title = match.group(1).strip() if match else p.stem
    return title, text


def _load_pdf(path: str) -> tuple[str, str]:
    reader = PdfReader(path)
    title = Path(path).stem
    parts: list[str] = []
    for page in reader.pages:
        t = page.extract_text()
        if t:
            parts.append(t)
    return title, "\n\n".join(parts)


async def _load_url(url: str) -> tuple[str, str]:
    async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
        resp = await client.get(url, headers={"User-Agent": "KnowledgeBase/1.0"})
        resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    # 移除 script/style
    for tag in soup(["script", "style", "nav", "footer", "header"]):
        tag.decompose()
    title = soup.title.string.strip() if soup.title and soup.title.string else url
    text = soup.get_text(separator="\n")
    # 压缩空行
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return title, text
