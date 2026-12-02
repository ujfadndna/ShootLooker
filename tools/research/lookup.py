#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""一手文献 / 仓库检索：直连官方 API，结果自带 DOI、arXiv ID 或仓库地址，可逐条核验。

用法:
  python tools\\research\\lookup.py crossref "<题名或关键词>" [--rows 5] [--from 1990] [--until 2026] [--abstract]
  python tools\\research\\lookup.py openalex "<关键词>" [--rows 5] [--from 1990] [--until 2026]   限额宽，带 DOI / OA 全文链接
  python tools\\research\\lookup.py arxiv    "<关键词，可用 ti: / au: / abs: 前缀>" [--rows 5] [--abstract]
  python tools\\research\\lookup.py github   "<仓库搜索词>" [--rows 5] [--lang Python]
  python tools\\research\\lookup.py fetch    <url> [保存路径] [--grep 正则] [--max N]
      fetch 取原文（README / 文档 / API JSON）；不给保存路径只打印长度与开头。--grep 只打印命中行（前后各 1 行）。

crossref / arxiv / github 是索引，只证明"这篇东西存在、叫这个名字、发在哪"；结论要看 fetch 回来的原文。
网络受限时各子命令独立报错，不影响其它子命令。
"""
import argparse
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET

UA = "ShootLooker-research/0.1 (mailto:research@example.com)"


def get(url, accept="application/json", timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": accept})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", "replace")


def cut(s, n):
    s = re.sub(r"\s+", " ", s or "").strip()
    return s if len(s) <= n else s[: n - 1] + "…"


def cmd_crossref(a):
    q = {"rows": a.rows, "query.bibliographic": a.query,
         "select": "DOI,title,container-title,issued,author,is-referenced-by-count,type"}
    if a.frm or a.until:
        f = []
        if a.frm:
            f.append("from-pub-date:%s" % a.frm)
        if a.until:
            f.append("until-pub-date:%s" % a.until)
        q["filter"] = ",".join(f)
    items = json.loads(get("https://api.crossref.org/works?" + urllib.parse.urlencode(q)))["message"]["items"]
    for it in items:
        year = (it.get("issued", {}).get("date-parts") or [[None]])[0][0]
        authors = ", ".join(x.get("family", "") for x in it.get("author", [])[:4])
        print("DOI %s | %s | %s | %s | %s | cites %s | %s" % (
            it.get("DOI"), year, cut((it.get("title") or [""])[0], 150),
            cut((it.get("container-title") or [""])[0], 50), authors, it.get("is-referenced-by-count"), it.get("type")))
    print("CROSSREF n=%d" % len(items))


def cmd_arxiv(a):
    url = "https://export.arxiv.org/api/query?" + urllib.parse.urlencode(
        {"search_query": a.query, "max_results": a.rows, "sortBy": "relevance"})
    ns = {"a": "http://www.w3.org/2005/Atom"}
    root = ET.fromstring(get(url, accept="application/atom+xml"))
    n = 0
    for e in root.findall("a:entry", ns):
        n += 1
        aid = e.find("a:id", ns).text.rsplit("/", 1)[-1]
        title = cut(e.find("a:title", ns).text, 150)
        pub = (e.find("a:published", ns).text or "")[:10]
        authors = ", ".join(x.find("a:name", ns).text for x in e.findall("a:author", ns)[:4])
        print("ARXIV %s | %s | %s | %s" % (aid, pub, title, authors))
        if a.abstract:
            print("    " + cut(e.find("a:summary", ns).text, a.abstract))
    print("ARXIV n=%d" % n)


def cmd_github(a):
    q = {"q": a.query, "sort": "stars", "order": "desc", "per_page": a.rows}
    if a.lang:
        q["q"] += " language:" + a.lang
    items = json.loads(get("https://api.github.com/search/repositories?" + urllib.parse.urlencode(q),
                           accept="application/vnd.github+json"))["items"]
    for it in items:
        lic = (it.get("license") or {}).get("spdx_id")
        print("GITHUB %s | ★%d | pushed %s | %s | %s" % (
            it["full_name"], it["stargazers_count"], (it.get("pushed_at") or "")[:10], lic, cut(it.get("description"), 140)))
    print("GITHUB n=%d" % len(items))


def cmd_fetch(a):
    text = get(a.url, accept="*/*", timeout=a.timeout)
    if a.path:
        d = os.path.dirname(os.path.abspath(a.path))
        os.makedirs(d, exist_ok=True)
        with open(a.path, "w", encoding="utf-8") as fh:
            fh.write(text)
        print("FETCH %s -> %s (%d chars)" % (a.url, a.path, len(text)))
        return
    print("FETCH %s (%d chars)" % (a.url, len(text)))
    if a.grep:
        lines = text.splitlines()
        rx = re.compile(a.grep, re.I)
        shown = 0
        for i, line in enumerate(lines):
            if rx.search(line):
                for j in (i - 1, i, i + 1):
                    if 0 <= j < len(lines):
                        print("%5d| %s" % (j + 1, cut(lines[j], a.width)))
                print("      ---")
                shown += 1
                if shown >= a.max:
                    break
    else:
        print(cut(text, a.max))


def cmd_openalex(a):
    q = {"search": a.query, "per_page": a.rows, "mailto": "research@example.com",
         "select": "doi,title,publication_year,primary_location,cited_by_count,type,open_access,authorships"}
    f = []
    if a.frm:
        f.append("publication_year:>%s" % (int(a.frm) - 1))
    if a.until:
        f.append("publication_year:<%s" % (int(a.until) + 1))
    if f:
        q["filter"] = ",".join(f)
    items = json.loads(get("https://api.openalex.org/works?" + urllib.parse.urlencode(q)))["results"]
    for it in items:
        src = ((it.get("primary_location") or {}).get("source") or {}).get("display_name")
        authors = ", ".join(x["author"]["display_name"] for x in (it.get("authorships") or [])[:4])
        oa = (it.get("open_access") or {}).get("oa_url")
        print("OPENALEX %s | %s | %s | %s | %s | cites %s | %s%s" % (
            (it.get("doi") or "").replace("https://doi.org/", ""), it.get("publication_year"),
            cut(it.get("title") or "", 150), cut(src, 45), authors, it.get("cited_by_count"), it.get("type"),
            (" | OA " + oa) if oa else ""))
    print("OPENALEX n=%d" % len(items))


def cmd_batch(a):
    """按清单批量跑：每行 "crossref|rows=3|from=1990|查询词"；# 开头为注释。同一 API 之间留间隔，避免限流。"""
    last = None
    with open(a.path, encoding="utf-8") as fh:
        for ln, line in enumerate(fh, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("|")
            cmd, query = parts[0].strip(), parts[-1].strip()
            kv = dict(p.split("=", 1) for p in parts[1:-1])
            ns = argparse.Namespace(cmd=cmd, query=query, rows=int(kv.get("rows", 3)), frm=kv.get("from"),
                                    until=kv.get("until"), abstract=int(kv.get("abstract", 0)),
                                    lang=kv.get("lang"), width=260)
            print("## %d %s %s" % (ln, cmd, query))
            if last == "crossref" and cmd == "crossref":
                time.sleep(4.0)  # 连发 2–3 次就被 429，间隔拉到 4 s
            if last == "github" and cmd == "github":
                time.sleep(7.0)
            try:
                FUNCS[cmd](ns)
            except Exception as exc:  # noqa: BLE001
                print("%s_FAIL %r" % (cmd.upper(), exc)[:400])
            last = cmd


FUNCS = {"crossref": cmd_crossref, "openalex": cmd_openalex, "arxiv": cmd_arxiv, "github": cmd_github,
         "fetch": cmd_fetch, "batch": cmd_batch}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("crossref")
    p.add_argument("query")
    p.add_argument("--rows", type=int, default=5)
    p.add_argument("--from", dest="frm")
    p.add_argument("--until")
    p.add_argument("--abstract", type=int, default=0)
    p = sub.add_parser("openalex")
    p.add_argument("query")
    p.add_argument("--rows", type=int, default=5)
    p.add_argument("--from", dest="frm")
    p.add_argument("--until")
    p = sub.add_parser("arxiv")
    p.add_argument("query")
    p.add_argument("--rows", type=int, default=5)
    p.add_argument("--abstract", type=int, default=0)
    p = sub.add_parser("github")
    p.add_argument("query")
    p.add_argument("--rows", type=int, default=5)
    p.add_argument("--lang")
    p = sub.add_parser("fetch")
    p.add_argument("url")
    p.add_argument("path", nargs="?")
    p.add_argument("--grep")
    p.add_argument("--max", type=int, default=4000)
    p.add_argument("--timeout", type=int, default=30)
    p = sub.add_parser("batch")
    p.add_argument("path")
    a = ap.parse_args()
    a.width = 260
    try:
        FUNCS[a.cmd](a)
    except Exception as exc:  # noqa: BLE001 —— 网络工具：报清楚是哪个源失败即可（HTTP 错误带响应体前 200 字）
        body = exc.read()[:200] if hasattr(exc, "read") else b""
        print("%s_FAIL %r %s" % (a.cmd.upper(), exc, body.decode("utf-8", "replace")))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
