import java.nio.file.Path;
import java.nio.file.Files;
import java.io.PrintWriter;
import java.nio.charset.StandardCharsets;
import java.util.Base64;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;

import org.apache.lucene.index.DirectoryReader;
import org.apache.lucene.index.Term;
import org.apache.lucene.store.FSDirectory;
import org.apache.lucene.analysis.tokenattributes.CharTermAttribute;
import org.apache.lucene.util.Version;
import io.anserini.index.IndexCollection;

/** Only term statistics. No query execution or writes to the index. */
class DocFreq {
    public static void main(String[] args) throws Exception {
        String field = "contents";
        var decoder = Base64.getDecoder();
        var encoder = Base64.getEncoder();
        var cache = new LinkedHashMap<String, Integer>();
        try (var dir = FSDirectory.open(Path.of(args[0]));
             var reader = DirectoryReader.open(dir);
             var analyzer = IndexCollection.DEFAULT_ANALYZER;
             var output = new PrintWriter(Files.newBufferedWriter(Path.of(args[2])))) {
            if (reader.hasDeletions() || reader.numDocs() != Integer.parseInt(args[3])
                    || reader.getDocCount(field) <= 0) {
                throw new IllegalStateException("Unexpected index");
            }
            output.printf("%s\t%s\t%s\t%d\t%d%n", Version.LATEST, analyzer.getClass().getName(),
                          field, reader.numDocs(), reader.getDocCount(field));
            for (String line: Files.readAllLines(Path.of(args[1]))) {
                String[] parts = line.split("\t");
                String q = new String(decoder.decode(parts[1]), StandardCharsets.UTF_8);
                long start = System.nanoTime();
                var terms = new LinkedHashSet<String>();
                try (var stream = analyzer.tokenStream(field, q)) {
                    var attr = stream.addAttribute(CharTermAttribute.class);
                    stream.reset();
                    while (stream.incrementToken()) {
                        terms.add(attr.toString());
                    }
                    stream.end();
                }
                int before = cache.size();
                for (String term: terms) {
                    if (!cache.containsKey(term)) {
                        cache.put(term, reader.docFreq(new Term(field, term)));
                    }
                }
                long nanos = System.nanoTime() - start;
                output.printf("%s\t%d\t%d", parts[0], nanos, cache.size()-before);
                for (String term: terms) {
                    String encoded = encoder.encodeToString(term.getBytes(StandardCharsets.UTF_8));
                    output.printf("\t%s:%d", encoded, cache.get(term));
                }
                output.println();
            }
            if (output.checkError()) throw new java.io.IOException("df output");
            // Compare a deterministic sample against independent per-segment counts.
            int tested = 0;
            for (var e: cache.entrySet()) {
                int df = 0;
                for (var leaf: reader.leaves()) df += leaf.reader().docFreq(new Term(field, e.getKey()));
                if (df != e.getValue()) throw new IllegalStateException("leaf df mismatch");
                if (++tested == 20) break;
            }
            System.out.println("df terms=" + cache.size() + " leaf checks=" + tested);
        }
    }
}
