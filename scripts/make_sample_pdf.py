"""Generate the small synthetic PDF in examples/docs/ without extra dependencies.

The PDF uses the built-in Helvetica font, so it can only hold Latin text.
Hindi PDFs need an embedded Devanagari font; see the README limitations.

    python scripts/make_sample_pdf.py
"""

from __future__ import annotations

import sys
from pathlib import Path

PAGES: list[list[str]] = [
    [
        "Gram Jal Suraksha Yojana (Udaharan Pradesh) - Circular No. GJSY/2026/04",
        "",
        "Sample document for testing - not official. This scheme is entirely fictional",
        "and was written for the bharat-rag demo. Udaharan Pradesh is not a real state.",
        "",
        "1. Objective",
        "The scheme aims to give every rural household a functional household tap",
        "connection and to revive village ponds before the 2027 monsoon.",
        "",
        "2. Coverage",
        "All 1,240 gram panchayats of the state are covered. Villages with a groundwater",
        "level below 30 metres are treated as priority villages.",
        "",
        "3. Village Water Committee",
        "Each gram panchayat shall form a Village Water Committee of 10 members.",
        "At least 50 percent of the members shall be women. The committee plans works,",
        "monitors contractors and collects the monthly user charge.",
    ],
    [
        "4. Funding pattern",
        "The state government provides 90 percent of the cost of each approved work.",
        "The remaining 10 percent is contributed by the community, in cash or as labour.",
        "In priority villages the community contribution is reduced to 5 percent.",
        "",
        "5. User charge",
        "Each connected household pays a monthly user charge of Rs. 50 to the committee",
        "for operation and maintenance. Households below the poverty line are exempt.",
        "",
        "6. Timeline",
        "Village action plans must be submitted to the block office by 31 March 2027.",
        "All tap connections must be completed by 30 June 2027.",
        "",
        "7. Water quality",
        "Water samples from every village are tested twice a year at the district",
        "laboratory. Results are displayed on the panchayat notice board.",
    ],
]


def _escape(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", r"\(").replace(")", r"\)")


def build_pdf(pages: list[list[str]], title: str) -> bytes:
    objects: list[bytes] = []

    def add(obj: bytes) -> int:
        objects.append(obj)
        return len(objects)

    catalog = add(b"")  # placeholder, filled below
    pages_obj = add(b"")
    font = add(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    page_ids = []
    for lines in pages:
        ops = ["BT", "/F1 11 Tf", "14 TL", "56 790 Td"]
        for line in lines:
            ops.append(f"({_escape(line)}) Tj T*")
        ops.append("ET")
        stream = "\n".join(ops).encode("latin-1")
        content = add(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
        page_ids.append(
            add(
                b"<< /Type /Page /Parent %d 0 R /MediaBox [0 0 595 842] "
                b"/Resources << /Font << /F1 %d 0 R >> >> /Contents %d 0 R >>"
                % (pages_obj, font, content)
            )
        )
    kids = b" ".join(b"%d 0 R" % p for p in page_ids)
    objects[pages_obj - 1] = b"<< /Type /Pages /Kids [%s] /Count %d >>" % (kids, len(page_ids))
    objects[catalog - 1] = b"<< /Type /Catalog /Pages %d 0 R >>" % pages_obj
    info = add(
        b"<< /Title (%s) /Producer (bharat-rag make_sample_pdf.py) >>" % _escape(title).encode()
    )

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + obj + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    for off in offsets:
        out += b"%010d 00000 n \n" % off
    out += b"trailer\n<< /Size %d /Root %d 0 R /Info %d 0 R >>\nstartxref\n%d\n" % (
        len(objects) + 1,
        catalog,
        info,
        xref,
    )
    out += b"%" + b"%EOF\n"
    return bytes(out)


def main() -> int:
    target = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path("examples/docs/synthetic_gram_jal_circular_en.pdf")
    )
    target.write_bytes(build_pdf(PAGES, "Gram Jal Suraksha Yojana - sample circular (fictional)"))
    print(f"wrote {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
