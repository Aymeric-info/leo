#!/usr/bin/env python3
"""Search and read the literature from the terminal: arXiv, Semantic Scholar and OpenAlex,
merged and de-duplicated. Standard library only.

    papers.py search "reinforcement learning robotic painting brush stroke" [--limit 10]
              [--sources arxiv,s2,openalex] [--since 2022]
    papers.py show <arXiv:2401.01234 | DOI:10.x/y | S2 paper id>     abstract and metadata
    papers.py cites <id> [--limit 20]      who cites it (Semantic Scholar), most cited first
    papers.py refs <id> [--limit 30]       what it cites
    papers.py pdf <arXiv id> <out dir>     download the PDF into a directory of its own

Queries go to public APIs: put only the scientific topic in them, never the name of a
project, a person or a company. A Semantic Scholar key in `S2_API_KEY` raises its rate
limit; without one, a 429 is retried with a back-off.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

UA = "literature-search-cli/1.0"
S2 = "https://api.semanticscholar.org/graph/v1"
S2_FIELDS = "title,year,venue,citationCount,externalIds,abstract,url,authors,openAccessPdf"
ATOM = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}


def get(url: str, headers: dict | None = None, tries: int = 4) -> bytes:
    h = {"User-Agent": UA, **(headers or {})}
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=30) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code in (429, 500, 502, 503) and k < tries - 1:
                time.sleep(2 * (k + 1) ** 2)
                continue
            raise
        except urllib.error.URLError:
            if k < tries - 1:
                time.sleep(2)
                continue
            raise
    raise RuntimeError("unreachable")


def s2_headers() -> dict:
    key = os.environ.get("S2_API_KEY")
    return {"x-api-key": key} if key else {}


def norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (t or "").lower()).strip()


def paper(title, year, authors, venue="", cites=None, arxiv=None, doi=None, s2=None, url="", abstract=""):
    return {
        "title": (title or "").strip().replace("\n", " "),
        "year": year,
        "authors": authors or [],
        "venue": venue or "",
        "cites": cites,
        "arxiv": arxiv,
        "doi": doi,
        "s2": s2,
        "url": url,
        "abstract": re.sub(r"\s+", " ", abstract or "").strip(),
        "sources": [],
    }


# ── sources ──────────────────────────────────────────────────────────────────
def arxiv_search(q: str, limit: int) -> list[dict]:
    terms = " AND ".join(f"all:{w}" for w in re.findall(r"[\w-]+", q))
    url = "http://export.arxiv.org/api/query?" + urllib.parse.urlencode(
        {"search_query": terms, "start": 0, "max_results": limit, "sortBy": "relevance"}
    )
    root = ET.fromstring(get(url))
    out = []
    for e in root.findall("a:entry", ATOM):
        aid = e.findtext("a:id", "", ATOM).rsplit("/abs/", 1)[-1]
        aid = re.sub(r"v\d+$", "", aid)
        p = paper(
            e.findtext("a:title", "", ATOM),
            int(e.findtext("a:published", "0000", ATOM)[:4]),
            [a.findtext("a:name", "", ATOM) for a in e.findall("a:author", ATOM)],
            venue=e.findtext("arxiv:journal_ref", "", ATOM) or "arXiv",
            arxiv=aid,
            doi=e.findtext("arxiv:doi", None, ATOM),
            url=f"https://arxiv.org/abs/{aid}",
            abstract=e.findtext("a:summary", "", ATOM),
        )
        out.append(p)
    return out


def s2_paper(d: dict) -> dict:
    ext = d.get("externalIds") or {}
    return paper(
        d.get("title"),
        d.get("year"),
        [a.get("name", "") for a in d.get("authors") or []],
        venue=d.get("venue"),
        cites=d.get("citationCount"),
        arxiv=ext.get("ArXiv"),
        doi=ext.get("DOI"),
        s2=d.get("paperId"),
        url=d.get("url", ""),
        abstract=d.get("abstract") or "",
    )


def s2_search(q: str, limit: int, since: int | None) -> list[dict]:
    params = {"query": q, "limit": min(limit, 100), "fields": S2_FIELDS}
    if since:
        params["year"] = f"{since}-"
    d = json.loads(get(f"{S2}/paper/search?" + urllib.parse.urlencode(params), s2_headers()))
    return [s2_paper(x) for x in d.get("data") or []]


def openalex_search(q: str, limit: int, since: int | None) -> list[dict]:
    params = {"search": q, "per-page": min(limit, 50)}
    if since:
        params["filter"] = f"from_publication_date:{since}-01-01"
    d = json.loads(get("https://api.openalex.org/works?" + urllib.parse.urlencode(params)))
    out = []
    for w in d.get("results") or []:
        inv = w.get("abstract_inverted_index") or {}
        words = sorted((i, word) for word, idx in inv.items() for i in idx)
        doi = (w.get("doi") or "").replace("https://doi.org/", "") or None
        arxiv = None
        for loc in w.get("locations") or []:
            m = re.search(r"arxiv\.org/(?:abs|pdf)/([\d.]+)", (loc.get("landing_page_url") or ""))
            if m:
                arxiv = m.group(1)
        src = ((w.get("primary_location") or {}).get("source") or {}).get("display_name", "")
        out.append(
            paper(
                w.get("title"),
                w.get("publication_year"),
                [a["author"]["display_name"] for a in w.get("authorships") or [] if a.get("author")],
                venue=src,
                cites=w.get("cited_by_count"),
                arxiv=arxiv,
                doi=doi,
                url=w.get("id", ""),
                abstract=" ".join(word for _, word in words),
            )
        )
    return out


# ── merging and printing ─────────────────────────────────────────────────────
def merge(groups: list[tuple[str, list[dict]]]) -> list[dict]:
    seen: dict[str, dict] = {}
    order: list[dict] = []
    for name, papers in groups:
        for p in papers:
            keys = [
                k
                for k in (
                    p["arxiv"] and f"arxiv:{p['arxiv']}",
                    p["doi"] and f"doi:{p['doi'].lower()}",
                    f"t:{norm_title(p['title'])}",
                )
                if k
            ]
            hit = next((seen[k] for k in keys if k in seen), None)
            if hit is None:
                hit = p
                order.append(hit)
            else:
                for f in ("arxiv", "doi", "s2", "abstract", "venue"):
                    if not hit.get(f) and p.get(f):
                        hit[f] = p[f]
                if p["cites"] is not None:
                    hit["cites"] = max(hit["cites"] or 0, p["cites"])
            hit["sources"].append(name)
            for k in keys:
                seen[k] = hit
    return order


def ident(p: dict) -> str:
    if p.get("arxiv"):
        return f"arXiv:{p['arxiv']}"
    if p.get("doi"):
        return f"DOI:{p['doi']}"
    return f"S2:{p['s2']}" if p.get("s2") else p.get("url", "")


def line(p: dict) -> str:
    au = ", ".join(p["authors"][:3]) + (" et al." if len(p["authors"]) > 3 else "")
    cites = f" · {p['cites']} cites" if p.get("cites") is not None else ""
    src = f" · [{','.join(sorted(set(p['sources'])))}]" if p.get("sources") else ""
    return f"- [{p.get('year') or '?'}] **{p['title']}** — {au} — {p.get('venue') or '–'}{cites} · {ident(p)}{src}"


def resolve(pid: str) -> str:
    """An id as Semantic Scholar takes it."""
    if re.match(r"^\d{4}\.\d{4,5}(v\d+)?$", pid):
        return "arXiv:" + re.sub(r"v\d+$", "", pid)
    if pid.startswith("10."):
        return f"DOI:{pid}"
    return pid.replace("S2:", "")


# ── commands ─────────────────────────────────────────────────────────────────
def cmd_search(a) -> None:
    groups = []
    for src in a.sources.split(","):
        try:
            if src == "arxiv":
                ps = arxiv_search(a.query, a.limit)
                if a.since:
                    ps = [p for p in ps if (p["year"] or 0) >= a.since]
            elif src == "s2":
                ps = s2_search(a.query, a.limit, a.since)
            elif src == "openalex":
                ps = openalex_search(a.query, a.limit, a.since)
            else:
                print(f"(unknown source {src})", file=sys.stderr)
                continue
            groups.append((src, ps))
        except Exception as e:  # one source down must not hide the others
            print(f"({src} failed: {e})", file=sys.stderr)
    merged = merge(groups)
    merged.sort(key=lambda p: (-len(set(p["sources"])), -(p["cites"] or 0)))
    print(f"{len(merged)} papers for: {a.query}\n")
    for p in merged:
        print(line(p))


def cmd_show(a) -> None:
    pid = resolve(a.id)
    p = None
    try:
        p = s2_paper(
            json.loads(
                get(f"{S2}/paper/{urllib.parse.quote(pid, safe=':')}?fields={S2_FIELDS}", s2_headers())
            )
        )
    except Exception as e:
        print(f"(Semantic Scholar: {e})", file=sys.stderr)
    if (p is None or not p["abstract"]) and pid.startswith("arXiv:"):
        url = "http://export.arxiv.org/api/query?" + urllib.parse.urlencode({"id_list": pid[6:]})
        root = ET.fromstring(get(url))
        e = root.find("a:entry", ATOM)
        if e is not None:
            ax = paper(
                e.findtext("a:title", "", ATOM),
                int(e.findtext("a:published", "0000", ATOM)[:4]),
                [x.findtext("a:name", "", ATOM) for x in e.findall("a:author", ATOM)],
                venue="arXiv",
                arxiv=pid[6:],
                url=f"https://arxiv.org/abs/{pid[6:]}",
                abstract=e.findtext("a:summary", "", ATOM),
            )
            p = ax if p is None else {**p, "abstract": ax["abstract"]}
    if p is None:
        sys.exit(f"not found: {a.id}")
    print(line(p))
    print(f"\nurl: {p.get('url')}")
    if p.get("arxiv"):
        print(f"html: https://arxiv.org/html/{p['arxiv']}  pdf: https://arxiv.org/pdf/{p['arxiv']}")
    print(f"\n{p.get('abstract') or '(no abstract)'}")


def cmd_links(a, kind: str) -> None:
    pid = urllib.parse.quote(resolve(a.id), safe=":")
    field = "citingPaper" if kind == "citations" else "citedPaper"
    url = f"{S2}/paper/{pid}/{kind}?fields=title,year,venue,citationCount,externalIds,authors&limit={min(a.limit, 1000)}"
    d = json.loads(get(url, s2_headers()))
    ps = [s2_paper(x[field]) for x in d.get("data") or [] if x.get(field)]
    ps.sort(key=lambda p: -(p["cites"] or 0))
    print(f"{len(ps)} {'citing' if kind == 'citations' else 'cited'} papers\n")
    for p in ps:
        print(line(p))


def cmd_pdf(a) -> None:
    aid = re.sub(r"^arXiv:", "", a.id)
    out = Path(a.out) / f"{aid.replace('/', '_')}.pdf"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(get(f"https://arxiv.org/pdf/{aid}"))
    print(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search")
    s.add_argument("query")
    s.add_argument("--limit", type=int, default=10)
    s.add_argument("--sources", default="arxiv,s2,openalex")
    s.add_argument("--since", type=int)
    sh = sub.add_parser("show")
    sh.add_argument("id")
    for name in ("cites", "refs"):
        c = sub.add_parser(name)
        c.add_argument("id")
        c.add_argument("--limit", type=int, default=20)
    pd = sub.add_parser("pdf")
    pd.add_argument("id")
    pd.add_argument("out")
    a = ap.parse_args()
    if a.cmd == "search":
        cmd_search(a)
    elif a.cmd == "show":
        cmd_show(a)
    elif a.cmd == "cites":
        cmd_links(a, "citations")
    elif a.cmd == "refs":
        cmd_links(a, "references")
    else:
        cmd_pdf(a)


if __name__ == "__main__":
    main()
