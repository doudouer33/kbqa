"""Convert verified Wikipedia articles into resumable 100-word JSONL shards."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory


SEGMENTER = "whitespace-100-v1"
SNAPSHOT = "20231101.en"
WORDS_PER_PASSAGE = 100


def file_sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def segment(source, expected_sha256, target):
    import pyarrow.parquet as parquet

    identity = {
        "source": source.name,
        "source_sha256": expected_sha256,
        "segmenter": SEGMENTER,
        "snapshot": SNAPSHOT,
    }
    if file_sha256(source) != expected_sha256:
        raise ValueError(f"Source shard checksum mismatch: {source}")
    with parquet.ParquetFile(source) as source_file:
        batches = source_file.iter_batches(batch_size=512, columns=["id", "url", "title", "text"])
        rows = (article for batch in batches for article in batch.to_pylist())
        return write_segment(target, identity, rows, source_file.metadata.num_rows)


def write_segment(target, identity, rows, expected_articles):
    if target.exists():
        manifest = json.loads((target / "manifest.json").read_text(encoding="utf-8"))
        if any(manifest.get(key) != value for key, value in identity.items()):
            raise ValueError(f"Different source or settings for completed shard: {target}")
        for name, digest in manifest["files_sha256"].items():
            if file_sha256(target / name) != digest:
                raise ValueError(f"Completed shard checksum mismatch: {target / name}")
        return manifest

    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{target.name}-", dir=target.parent) as temporary:
        staged = Path(temporary) / "shard"
        collection = staged / "collection"
        collection.mkdir(parents=True)
        article_ids = staged / "article_ids.txt"
        passages = collection / "passages.jsonl"
        article_count = passage_count = short_count = empty_count = word_count = 0
        with (
            passages.open("w", encoding="utf-8") as output,
            article_ids.open("w", encoding="utf-8") as ids,
        ):
            for article in rows:
                article_id = article["id"]
                if not isinstance(article_id, str) or not article_id.isascii() or not article_id.isdigit():
                    raise ValueError(f"Invalid Wikipedia article ID for {target}")
                if not all(isinstance(article[field], str) and article[field]
                           for field in ("url", "title")) or not isinstance(article["text"], str):
                    raise ValueError(f"Missing article fields for {article_id} in {target}")
                ids.write(f"{article_id}\n")
                article_count += 1
                words = article["text"].split()
                word_count += len(words)
                empty_count += not words
                short_count += bool(len(words) % WORDS_PER_PASSAGE)
                for start in range(0, len(words), WORDS_PER_PASSAGE):
                    paragraph = start // WORDS_PER_PASSAGE
                    document = {
                        "id": f'{identity["snapshot"]}:{article_id}:{paragraph:06d}',
                        "article_id": article_id,
                        "title": article["title"],
                        "url": article["url"],
                        "contents": " ".join(words[start:start + WORDS_PER_PASSAGE]),
                    }
                    output.write(json.dumps(document, ensure_ascii=False, separators=(",", ":")) + "\n")
                    passage_count += 1
        if article_count != expected_articles:
            raise ValueError(f"Article count mismatch for {target}")
        manifest = {
            **identity,
            "articles": article_count,
            "empty_articles": empty_count,
            "passages": passage_count,
            "short_passages": short_count,
            "words": word_count,
            "passage_bytes": passages.stat().st_size,
            "files_sha256": {str(path.relative_to(staged)): file_sha256(path) for path in (passages, article_ids)},
        }
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staged.rename(target)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    print(json.dumps(segment(args.source, args.sha256, args.target), ensure_ascii=False))


if __name__ == "__main__":
    main()
