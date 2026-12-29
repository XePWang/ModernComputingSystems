"""Join the two November 2024 lists used in Chapter 01.

With no arguments, read the official list pages. For offline verification,
pass saved copies of the TOP500 and HPCG pages in that order.
"""

import argparse
from decimal import Decimal
from html.parser import HTMLParser
from pathlib import Path


class ResultsTable(HTMLParser):
    def __init__(self):
        super().__init__()
        self.cells = []
        self.cell = None
        self.system = None
        self.rows = {}
        self.headers = []

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.cells = []
            self.system = None
        elif tag in ("td", "th"):
            self.cell = []
        elif tag == "a" and self.cell is not None:
            href = dict(attrs).get("href", "").rstrip("/")
            if href.startswith("/system/"):
                self.system = href.split("/")[-1]

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.cell is not None:
            self.cells.append(" ".join("".join(self.cell).split()))
            self.cell = None
        elif tag == "tr" and self.cells:
            if self.cells[0] == "Rank":
                self.headers = list(self.cells)
            elif self.system:
                if self.system in self.rows or len(self.cells) != len(self.headers):
                    raise ValueError(f"Unexpected result layout for {self.system}")
                self.rows[self.system] = dict(zip(self.headers, self.cells))


def table(path, edition):
    html = path.read_text(encoding="utf-8")
    parser = ResultsTable()
    parser.feed(html)
    return parser.rows


def numeric(row, key):
    return Decimal(row[key].replace(",", ""))


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("pages", nargs="*", type=Path)
    pages = args.parse_args().pages
    if len(pages) != 2:
        args.error("Provide both saved lists.")
    hpl, hpcg = [table(path, edition) for path, edition in
                 zip(pages, ("top500", "hpcg"))]
    print("machine  HPL_rank  HPCG_rank  HPL_PF/s  HPCG_PF/s  Rpeak_PF/s")
    for name, key in [("Frontier", "180047"), ("Fugaku", "179807")]:
        a, b = hpl[key], hpcg[key]
        assert a["Rank"] == b["TOP500 Rank"] and a["Cores"] == b["Cores"]
        assert numeric(a, "Rmax (PFlop/s)") == numeric(b, "Rmax (PFlop/s)")
        hpcg_pf = numeric(b, "HPCG (TFlop/s)") / 1000
        print(name, a["Rank"], b["Rank"], numeric(a, "Rmax (PFlop/s)"),
              hpcg_pf, numeric(a, "Rpeak (PFlop/s)"))
