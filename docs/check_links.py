"""Validate the generated HTML, including source backlinks and static assets."""

from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit


class Document(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.links = []
        self.ids = set()
        self.feed(path.read_text(encoding="utf-8"))
        self.close()

    def handle_starttag(self, tag, attrs):
        for name, value in attrs:
            if name == "id":
                self.ids.add(value)
            elif name in ("href", "src") and value:
                self.links.append(value)


def main():
    root = Path(__file__).resolve().parent / "build" / "html"
    docs = {p: Document(p) for p in root.rglob("*.html")}
    if not docs:
        raise SystemExit("Build the HTML documentation first")
    checked = 0
    broken = []
    for path, doc in docs.items():
        for href in doc.links:
            url = urlsplit(href)
            if url.scheme or url.netloc:
                continue
            checked += 1
            target = (path.parent / unquote(url.path)).resolve() if url.path else path
            fragment = unquote(url.fragment)
            if not target.is_file() or (fragment and target in docs and fragment not in docs[target].ids):
                broken.append(f"{path.relative_to(root)} -> {href}")
    print(f"Checked {checked} internal links and assets across {len(docs)} pages.")
    if broken:
        raise SystemExit("\n".join(broken))


if __name__ == "__main__":
    main()
