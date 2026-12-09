"""Diagnose article availability in the accepted Wikipedia snapshot."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from unicodedata import normalize
from urllib.parse import unquote, urlencode
from urllib.request import Request, urlopen

from .frames_gate0 import article_key, sha256
from .g1_retrieval import read_sample
from .ops.wiki_verify import SHARD_COUNT, SOURCE_ARTICLES
from .storage import export_json


EN = "en.wikipedia.org"
SNAPSHOT_DATE = "2023-11-01"
SOURCES_SHA = "66b3a63005acf429f436dcf1c665ae8e9eea7257a4d464b7f9c0313b976b3ef1"


def title_spelling(title):
    return normalize("NFC", " ".join(title.replace("_", " ").split()))


def title_key(title):
    return normalize("NFC", title_spelling(title).casefold())


def gold_keys(q):
    if q["dataset"] == "frames":
        keys = defaultdict(list)
        for link in q["gold_links"]:
            host, title = article_key(link)
            keys[(host, title_key(title))].append(link)
        return dict(keys)
    return {(EN, title_key(title)): [] for title in q["gold_titles"]}


def scan_titles(wiki, titles, article_ids=()):
    from pyarrow.parquet import ParquetFile

    sources = (wiki / "sources.tsv").read_text().splitlines()
    if len(sources) != SHARD_COUNT or sha256(wiki / "source-tree.json") != SOURCES_SHA:
        raise ValueError("Unexpected Wikipedia source manifest")
    matches = defaultdict(list)
    by_id = {}
    scanned = 0
    for line in sources:
        digest, length, relative = line.split("\t")
        raw = wiki / "raw" / Path(relative).name
        manifest = json.loads((wiki / "passages" / raw.stem / "manifest.json").read_text())
        if raw.stat().st_size != int(length) or manifest["source_sha256"] != digest:
            raise ValueError(f"Unexpected input shard identity: {raw.name}")
        with ParquetFile(raw) as shard:
            if shard.metadata.num_rows != manifest["articles"] or manifest["empty_articles"]:
                raise ValueError(f"Article counts differ in {raw.name}")
            for batch in shard.iter_batches(batch_size=32_768, columns=["id", "title"]):
                scanned += batch.num_rows
                for article_id, title in zip(batch.column("id").to_pylist(), batch.column("title").to_pylist()):
                    key = title_key(title)
                    if key in titles:
                        matches[key].append(dict(article_id=article_id, title=title))
                    if article_id in article_ids:
                        by_id[article_id] = dict(article_id=article_id, title=title)
    if scanned != SOURCE_ARTICLES:
        raise ValueError(f"Scanned {scanned} articles, expected {SOURCE_ARTICLES}")
    return dict(matches), by_id


def wiki_api(**params):
    url = f"https://{EN}/w/api.php?" + urlencode(dict(action="query", format="json", formatversion=2, **params))
    request = Request(url, headers={"User-Agent": "TokenES-R-G1/1.0 (https://github.com/doudouer33/kbqa)"})
    with urlopen(request, timeout=15) as response:
        data = json.load(response)
    if "error" in data:
        raise ValueError(data["error"])
    return data


def lookup_live(titles):
    from itertools import batched

    responses = []
    lookups = {}
    for chunk in batched(sorted(titles), 25):
        try:
            response = wiki_api(titles="|".join(chunk), redirects=1, prop="info")
        except (OSError, ValueError) as error:
            response = dict(lookup_error=str(error))
        responses.append(dict(request_titles=chunk, response=response))
        if "lookup_error" in response:
            lookups.update({title_key(title): dict(status="lookup_error") for title in chunk})
            continue
        query = response["query"]
        normalized = {item["from"]: item["to"] for item in query.get("normalized", [])}
        redirects = {item["from"]: item for item in query.get("redirects", [])}
        pages = {page["title"]: page for page in query["pages"]}
        for title in chunk:
            target = normalized.get(title, title)
            chain = []
            while target in redirects and redirects[target] not in chain:
                redirect = redirects[target]
                chain.append(redirect)
                target = redirect["to"]
            page = pages.get(target, {})
            page_id = page.get("pageid") if page.get("ns") == 0 else None
            status = "live_page" if page_id else "live_missing_or_nonarticle"
            lookups[title_key(title)] = dict(status=status, redirects=chain, target=target,
                                             page_id=str(page_id) if page_id else None)
    return lookups, responses


def classify(target, matches, live, by_id, spellings=()):
    if len(matches) == 1:
        return dict(status="direct", snapshot=matches[0])
    if len(matches) > 1:
        exact = [candidate for candidate in matches if title_spelling(candidate["title"]) in spellings]
        if len(exact) == 1 and len(spellings) == 1:
            return dict(status="direct", snapshot=exact[0], casefold_collision=matches)
        return dict(status="ambiguous_title", candidates=matches)
    host, title = target
    if host != EN:
        return dict(status="non_english" if host.endswith(".wikipedia.org") else "unresolved_locator")
    if title.startswith("/w/index.php?"):
        return dict(status="unresolved_locator")
    if live is None:
        return dict(status="title_absent")
    snapshot = by_id.get(live.get("page_id"))
    if snapshot:
        if "encoding_repair" in live:
            status = "encoding_repair_to_snapshot"
        else:
            status = "redirect_to_snapshot" if live["redirects"] else "live_page_id_to_snapshot"
        return dict(status=status, snapshot=snapshot, live=live)
    return dict(status="absent_from_snapshot" if live["status"] == "live_page" else live["status"], live=live)


def diagnose(args):
    sample, questions = read_sample(args.sample)
    targets = defaultdict(set)
    spellings = defaultdict(set)
    frames_links = defaultdict(list)
    for q in questions:
        if not q["gold_titles"]:
            continue
        dataset = q["dataset"]
        for host, title in ((article_key(link) for link in q["gold_links"]) if dataset == "frames"
                            else ((EN, title) for title in q["gold_titles"])):
            spellings[dataset, host, title_key(title)].add(title_spelling(title))
        targets[dataset].update(gold_keys(q))
        if dataset == "frames":
            for key, links in gold_keys(q).items():
                frames_links[key].extend(links)

    titles = {title for keys in targets.values() for host, title in keys if host == EN}
    direct, _ = scan_titles(args.wiki, titles)
    pending = {article_key(links[0])[1] for (host, title), links in frames_links.items()
               if host == EN and title not in direct and not title.startswith("/w/index.php?")}
    live, responses = lookup_live(pending)
    repairs = {title: unquote(title) for title in pending if unquote(title) != title
               and live[title_key(title)]["status"] == "live_missing_or_nonarticle"}
    repaired, repair_responses = lookup_live(repairs.values())
    responses.extend(repair_responses)
    for original, decoded in repairs.items():
        detail = repaired[title_key(decoded)]
        if detail.get("page_id"):
            live[title_key(original)] = dict(detail, encoding_repair=dict(original=original, decoded=decoded))
    ids = {row["page_id"] for row in live.values() if row.get("page_id")}
    _, by_id = scan_titles(args.wiki, set(), ids) if ids else ({}, {})
    for detail in live.values():
        page_id = detail.get("page_id")
        if not page_id or page_id in by_id:
            continue
        try:
            response = wiki_api(pageids=page_id, prop="revisions", rvprop="timestamp", rvdir="newer", rvlimit=1)
            revisions = response["query"]["pages"][0].get("revisions", [])
            detail["earliest_visible_revision"] = revisions[0]["timestamp"] if revisions else None
        except (OSError, ValueError) as error:
            response = dict(lookup_error=str(error))
        responses.append(dict(request_page_id=page_id, response=response))

    output = []
    for dataset, keys in targets.items():
        for host, title in sorted(keys):
            hits = direct.get(title, []) if host == EN else []
            lookup = live.get(title) if dataset == "frames" and host == EN else None
            detail = classify((host, title), hits, lookup, by_id, spellings[dataset, host, title])
            output.append(dict(dataset=dataset, host=host, title_key=title, **detail,
                               gold_links=sorted(set(frames_links.get((host, title), []))) if dataset == "frames" else []))
    export_json(args.sample / "article_coverage.jsonl", output, lines=True)
    export_json(args.sample / "wikimedia_resolution.json", responses)
    export_json(args.sample / "article_coverage_manifest.json", dict(
        questions_sha256=sample["questions_sha256"], source_tree_sha256=SOURCES_SHA, articles_scanned=SOURCE_ARTICLES,
        code_sha256=sha256(Path(__file__)), snapshot_date=SNAPSHOT_DATE,
        status_counts=dict(Counter(row["status"] for row in output)),
    ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--wiki", type=Path, required=True)
    diagnose(parser.parse_args())


if __name__ == "__main__":
    main()
