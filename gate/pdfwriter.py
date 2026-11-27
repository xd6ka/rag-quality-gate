"""Minimal multi-page PDF writer: base-14 font, absolute lines, no dependencies.

The corpus has to be reproducible and its page boundaries have to be known exactly,
because the answer-quality gate scores *which page* a citation points at. A library
would give byte-different output for the same input; a writer this project owns keeps
the fixture stable and makes the ground truth checkable by construction.
"""
from pathlib import Path

PAGE_WIDTH = 595
PAGE_HEIGHT = 842


def _escape(text: str) -> str:
    return text.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")


def _page_stream(lines: list[tuple[float, float, float, str]]) -> bytes:
    """``lines`` is (x, y, size, text); y counts up from the bottom of the page."""
    parts = ["BT"]
    for x, y, size, text in lines:
        parts.append(f"/F1 {size} Tf 1 0 0 1 {x:.2f} {y:.2f} Tm ({_escape(text)}) Tj")
    parts.append("ET")
    return ("\n".join(parts) + "\n").encode("cp1252", errors="replace")


def write_pdf(path: Path | str, pages: list[list[tuple[float, float, float, str]]]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    page_count = len(pages)
    # 1 catalog, 2 pages tree, 3 font, then (page, contents) pairs from object 4 on.
    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [" + b" ".join(f"{4 + 2 * i} 0 R".encode() for i in range(page_count)) + f"] /Count {page_count}".encode() + b" >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    ]
    for index, lines in enumerate(pages):
        stream = _page_stream(lines)
        objects.append(
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 "
            + f"{PAGE_WIDTH} {PAGE_HEIGHT}".encode()
            + b"] /Resources << /Font << /F1 3 0 R >> >> /Contents "
            + f"{5 + 2 * index} 0 R".encode()
            + b" >>"
        )
        objects.append(b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"endstream")

    out = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"

    xref_at = len(out)
    out += f"xref\n0 {len(objects) + 1}\n".encode()
    out += b"0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_at}\n%%EOF\n".encode()

    path.write_bytes(bytes(out))
    return path
