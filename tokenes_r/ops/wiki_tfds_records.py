"""Read the two string features in the verified TFDS Wikipedia TFRecord files."""

from functools import lru_cache
import json
from struct import Struct
from urllib.parse import quote

from .wiki_tfds_download import ARTICLES, SHARDS, sha256, shard_name

HEADER = Struct("<QI")
MAX_RECORD_BYTES = 64 * 1024 * 1024
ARTICLE_ID_STRIDE = 1_000_000
DATASET_INFO_SHA256 = "20d20088b5e32b4f5ed019049b4e33258974f47cb45b63fcfc8e1cf39ab6ea10"


@lru_cache(maxsize=1)
def example_type():
    from google.protobuf import descriptor_pb2, descriptor_pool, message_factory

    # tf.train.Example -> Features.feature map -> Feature.bytes_list -> BytesList.value.
    schema = descriptor_pb2.FileDescriptorProto(name="tfds_wikipedia_example.proto", package="tensorflow")
    bytes_list = schema.message_type.add(name="BytesList")
    bytes_list.field.add(name="value", number=1, label=3, type=12)
    feature = schema.message_type.add(name="Feature")
    feature.field.add(name="bytes_list", number=1, type=11, type_name=".tensorflow.BytesList")
    features = schema.message_type.add(name="Features")
    entry = features.nested_type.add(name="FeatureEntry")
    entry.options.map_entry = True
    entry.field.add(name="key", number=1, type=9)
    entry.field.add(name="value", number=2, type=11, type_name=".tensorflow.Feature")
    features.field.add(name="feature", number=1, label=3, type=11,
                       type_name=".tensorflow.Features.FeatureEntry")
    example = schema.message_type.add(name="Example")
    example.field.add(name="features", number=1, type=11, type_name=".tensorflow.Features")
    pool = descriptor_pool.DescriptorPool()
    pool.Add(schema)
    return message_factory.GetMessageClass(pool.FindMessageTypeByName("tensorflow.Example"))


def shard_lengths(root):
    metadata = root / "raw/dataset_info.json"
    if sha256(metadata) != DATASET_INFO_SHA256:
        raise ValueError("Unexpected official dataset_info.json")
    info = json.loads(metadata.read_bytes())
    split, = info["splits"]
    lengths = [int(value) for value in split["shardLengths"]]
    if split["name"] != "train" or len(lengths) != SHARDS or sum(lengths) != ARTICLES:
        raise ValueError("Unexpected TFDS split size")
    if not all(0 < length <= ARTICLE_ID_STRIDE for length in lengths):
        raise ValueError("TFDS record ordinal exceeds the article ID stride")
    return lengths


def read_articles(root, shard, expected_rows, *, full=False):
    path = root / "raw" / shard_name(shard)
    parse_example = example_type().FromString
    count = 0
    with path.open("rb") as stream:
        while header := stream.read(HEADER.size):
            size, _ = HEADER.unpack(header)
            if not 0 < size <= MAX_RECORD_BYTES or count >= expected_rows:
                raise ValueError(f"Invalid TFRecord size or count in {path} at row {count}")
            payload = stream.read(size)
            crc_footer = stream.read(4)
            if len(payload) != size or len(crc_footer) != 4:
                raise ValueError(f"Truncated TFRecord in {path} at row {count}")
            fields = parse_example(payload).features.feature
            if fields.keys() != {"title", "text"}:
                raise ValueError(f"Unexpected TFRecord features in {path} at row {count}")
            raw_title, = fields["title"].bytes_list.value
            raw_text, = fields["text"].bytes_list.value
            title = raw_title.decode()
            article_id = str(shard * ARTICLE_ID_STRIDE + count)
            if not title.strip():
                raise ValueError(f"Missing title in {path} at row {count}")
            if full:
                url = "https://en.wikipedia.org/wiki/" + quote(title.replace(" ", "_"), safe="()'!,")
                yield dict(id=article_id, title=title, url=url, text=raw_text.decode())
            else:
                yield article_id, title, bool(raw_text.decode().strip())
            count += 1
    if count != expected_rows:
        raise ValueError(f"Read {count} articles in {path}, expected {expected_rows}")
