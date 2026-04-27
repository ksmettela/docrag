"""One-off helper to (re)build sample.pdf. Run when the fixture changes."""

from pathlib import Path

import pymupdf  # type: ignore

OUT = Path(__file__).parent / "sample.pdf"


def main() -> None:
    doc = pymupdf.open()
    page1 = doc.new_page()
    page1.insert_text((72, 72), "Page one talks about apples.\n", fontsize=12)
    page2 = doc.new_page()
    page2.insert_text((72, 72), "Page two talks about bananas.\n", fontsize=12)
    doc.save(OUT)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
