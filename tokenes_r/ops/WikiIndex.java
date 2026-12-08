import java.nio.file.Path;

import org.apache.lucene.index.DirectoryReader;
import org.apache.lucene.index.IndexWriter;
import org.apache.lucene.index.IndexWriterConfig;
import org.apache.lucene.index.NoMergePolicy;
import org.apache.lucene.store.FSDirectory;

/** Count or assemble Pyserini Lucene shards using its bundled Lucene version. */
class WikiIndex {
    static int count(Path index) throws Exception {
        try (var directory = FSDirectory.open(index); var reader = DirectoryReader.open(directory)) {
            if (reader.hasDeletions()) {
                throw new IllegalStateException("Unexpected deletions in " + index);
            }
            return reader.numDocs();
        }
    }

    public static void main(String[] args) throws Exception {
        if (args.length == 2 && args[0].equals("count")) {
            System.out.println(count(Path.of(args[1])));
            return;
        }
        if (args.length < 4 || !args[0].equals("merge")) {
            throw new IllegalArgumentException("Usage: count INDEX | merge OUTPUT EXPECTED_DOCS SHARD...");
        }
        var output = Path.of(args[1]);
        int expected = Integer.parseInt(args[2]);
        int sourceCount = 0;
        for (int index = 3; index < args.length; index++) {
            sourceCount = Math.addExact(sourceCount, count(Path.of(args[index])));
        }
        if (sourceCount != expected) {
            throw new IllegalStateException("Source shards contain " + sourceCount + " documents, expected " + expected);
        }
        // Keep committed source segments so Lucene computes corpus-wide BM25 statistics on one index.
        var config = new IndexWriterConfig().setOpenMode(IndexWriterConfig.OpenMode.CREATE)
                                            .setMergePolicy(NoMergePolicy.INSTANCE);
        try (var directory = FSDirectory.open(output); var writer = new IndexWriter(directory, config)) {
            for (int index = 3; index < args.length; index++) {
                try (var shard = FSDirectory.open(Path.of(args[index]))) {
                    writer.addIndexes(shard);
                }
            }
        }
        if (count(output) != expected) {
            throw new IllegalStateException("Merged document count mismatch");
        }
        System.out.println(expected);
    }
}
