"""Measure the demo: does LSA find the right module, and does HNSW agree with exact search?

Queries and accepted modules were written by hand and not tuned afterwards (see QUERIES;
the accepted sets are generous). A hit means one of the top-10 results belongs to an accepted module.
Run: PYTHONPATH=build/python python3 demo/evaluate.py
"""
import platform
import sys
import time

import numpy as np

import semsearch as ss

QUERIES = [
    ("parse command line arguments", {"argparse", "optparse", "getopt"}),
    ("read and write csv files", {"csv"}),
    ("send an email message", {"smtplib", "email"}),
    ("run an external program and capture its output", {"subprocess"}),
    ("generate random numbers", {"random", "secrets"}),
    ("create a zip archive", {"zipfile", "shutil"}),
    ("format a date and time", {"datetime", "time", "calendar"}),
    ("serve web pages over http", {"http", "wsgiref"}),
    ("encode and decode json", {"json"}),
    ("match text with a regular expression", {"re", "fnmatch"}),
    ("copy files and directories", {"shutil"}),
    ("work with file paths", {"pathlib", "os", "glob"}),
    ("run tasks in parallel with threads", {"threading", "concurrent", "multiprocessing", "queue"}),
    ("write unit tests", {"unittest", "doctest"}),
    ("log messages to a file", {"logging"}),
    ("store data in a sqlite database", {"sqlite3", "dbm", "shelve"}),
    ("hash a password or compute a checksum", {"hashlib", "hmac", "zlib", "secrets"}),
    ("exact decimal arithmetic", {"decimal", "fractions"}),
    ("count items in a collection", {"collections", "statistics", "itertools"}),
    ("fetch a web page from a url", {"urllib", "http"}),
    ("serialize python objects to a file", {"pickle", "shelve", "marshal", "json"}),
    ("read configuration files with sections", {"configparser", "tomllib"}),
    ("asynchronous coroutines and event loop", {"asyncio"}),
    ("measure how long code takes to run", {"timeit", "cProfile", "profile", "time"}),
    ("temporary files and directories", {"tempfile"}),
    ("compress data with gzip", {"gzip", "zlib", "bz2", "lzma"}),
    ("inspect the signature of a function", {"inspect"}),
    ("handle socket network connections", {"socket", "socketserver", "selectors", "asyncio"}),
    ("wrap long lines of text", {"textwrap"}),
    ("parse xml documents", {"xml"}),
]


def hit_rate(rankings, docs):
    ok = 0
    for (q, accept), ranked in zip(QUERIES, rankings):
        ok += any(docs[i]["name"].split(".")[0] in accept for i in ranked[:10])
    return ok / len(QUERIES)


def main():
    docs = ss.stdlib_corpus()
    print(f"corpus: {len(docs)} docstrings, {platform.processor() or platform.machine()}, "
          f"python {platform.python_version()}, numpy {np.__version__}")
    texts = [ss.doc_text(d) for d in docs]
    qtexts = [q for q, _ in QUERIES]
    import vecdex
    print(f"vecdex simd: {vecdex.simd()}")
    print("\n| method | hit@10 | HNSW recall@10 vs exact | ms/query (HNSW, 1 thread) |\n|---|---|---|---|")
    base = None
    for dim in (32, 64, 128, 256):
        s = ss.Searcher.build(docs, dim=dim)
        kept = {d["name"]: i for i, d in enumerate(s.docs)}
        q = s.model.encode(qtexts)
        flat = vecdex.FlatIndex(s.model.dim, "cosine")
        flat.add(np.arange(len(s.docs), dtype=np.uint64), s.model.encode([ss.doc_text(d) for d in s.docs]))
        exact, _ = flat.search(q, 10)
        t = time.perf_counter()
        for _ in range(20):
            approx, _ = s.index.search(q, 10, ef=100)
        ms = (time.perf_counter() - t) / (20 * len(q)) * 1000
        rec = np.mean([len(set(a) & set(b)) / 10 for a, b in zip(exact, approx)])
        print(f"| LSA dim {dim} | {hit_rate(approx, s.docs):.2f} | {rec:.3f} | {ms:.3f} |")
        if dim == 128:
            base = s
    # Baseline: exact cosine on the full TF-IDF vectors (keyword matching, no latent space).
    m = base.model
    x = m.tfidf([ss.doc_text(d) for d in base.docs])
    scores = m.tfidf(qtexts) @ x.T
    ranked = np.argsort(-scores, axis=1)[:, :10]
    print(f"| plain TF-IDF, exact, {len(m.vocab)} terms | {hit_rate(ranked, base.docs):.2f} | n/a | n/a |")
    print(f"\n{len(QUERIES)} queries; hit@10 granularity is {1 / len(QUERIES):.3f}.")
    print("Misses at dim 128:")
    for (qq, accept), r in zip(QUERIES, base.index.search(m.encode(qtexts), 10, ef=100)[0]):
        if not any(base.docs[i]["name"].split(".")[0] in accept for i in r):
            print(f"  {qq!r}: got {[base.docs[i]['name'] for i in r[:3]]}")


if __name__ == "__main__":
    sys.path.insert(0, ".")
    main()
