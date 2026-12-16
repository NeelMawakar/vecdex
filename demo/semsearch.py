"""Semantic search over the Python standard library's documentation, on top of vecdex.

Corpus: the docstrings of public modules, classes, functions and methods in the
installed standard library (PSF license, read from your own Python, never
copied into this repository).

Embedding: latent semantic analysis (Deerwester et al., "Indexing by Latent
Semantic Analysis", 1990). Documents become TF-IDF vectors; the top singular
directions of the TF-IDF matrix give a low-dimensional space where words that
occur in the same documents end up close. There are no pretrained weights and
no network access. It is a lexical-statistical embedding, much weaker than a
neural model, and the README says so.
"""
import ast
import inspect
import json
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or that the this to was were will with "
    "not no if else can may should must which when where who how what use used using returns return "
    "default value values given also any all each other such than then there these those into".split())
SKIP_DIRS = {"test", "tests", "idlelib", "turtledemo", "lib2to3", "site-packages", "dist-packages", "__pycache__",
             "ensurepip", "pydoc_data", "venv", "config-3", "__phello__", "_pyrepl"}
_WORD = re.compile(r"[A-Z]+(?![a-z])|[A-Z]?[a-z]+")


def stem(w):
    for suf in ("ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 4:
            return w[: -len(suf)]
    return w


def tokenize(text):
    """Lowercase words; splits snake_case and CamelCase; drops stop words; light suffix stripping."""
    out = []
    for w in _WORD.findall(text):
        w = w.lower()
        if len(w) >= 2 and w not in STOPWORDS:
            out.append(stem(w))
    return out


# ---------------------------------------------------------------- corpus

def extract_docs(source, module):
    """Yield (qualified name, docstring) for public things with a real docstring in one source file."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return

    def clean(node):
        d = ast.get_docstring(node, clean=True)
        return inspect.cleandoc(d)[:1200] if d and len(d) >= 30 else None

    d = clean(tree)
    if d:
        yield module, d

    def walk(body, prefix):
        for node in body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and not node.name.startswith("_"):
                name = f"{prefix}.{node.name}"
                d = clean(node)
                if d:
                    yield name, d
                if isinstance(node, ast.ClassDef):
                    yield from walk(node.body, name)

    yield from walk(tree.body, module)


def stdlib_corpus(root=None):
    """List of {'name', 'doc'} from every public standard-library module under root, in a stable order."""
    import sysconfig
    root = Path(root or sysconfig.get_paths()["stdlib"])
    docs = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith((".", "_")))
        rel = Path(dirpath).relative_to(root).parts
        for f in sorted(filenames):
            if not f.endswith(".py") or (f.startswith("_") and f != "__init__.py"):
                continue
            parts = list(rel) + ([] if f == "__init__.py" else [f[:-3]])
            if not parts:
                continue
            try:
                src = (Path(dirpath) / f).read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            docs += [{"name": n, "doc": d} for n, d in extract_docs(src, ".".join(parts))]
    return docs


def doc_text(entry):
    """What gets embedded: the name (weighted by repeating it) and the docstring."""
    return f"{entry['name'].replace('.', ' ')} {entry['name'].split('.')[-1]} {entry['doc']}"


# ---------------------------------------------------------------- embedding

class Lsa:
    """TF-IDF followed by projection on the top `dim` right singular vectors (LSA)."""

    def __init__(self, vocab, idf, components):
        self.vocab, self.idf, self.components = vocab, idf, components  # components: (V, dim) float32
        self.dim = components.shape[1]

    @classmethod
    def fit(cls, texts, dim=128, max_vocab=4096, min_df=3, chunk=2000):
        toks = [tokenize(t) for t in texts]
        df = Counter(w for t in toks for w in dict.fromkeys(t))
        words = [w for w, c in df.most_common() if c >= min_df][:max_vocab]
        if len(words) < 2:
            raise ValueError("corpus too small: fewer than 2 words appear in min_df documents")
        vocab = {w: i for i, w in enumerate(sorted(words))}
        n = len(texts)
        idf = np.zeros(len(vocab), dtype=np.float32)
        for w, i in vocab.items():
            idf[i] = math.log((1 + n) / (1 + df[w])) + 1
        dim = min(dim, len(vocab))
        # Right singular vectors of X are the eigenvectors of X^T X, accumulated chunk by chunk
        # so the full document-term matrix is never held in memory.
        gram = np.zeros((len(vocab), len(vocab)), dtype=np.float64)
        for s in range(0, n, chunk):
            x = cls._tfidf(toks[s:s + chunk], vocab, idf)
            gram += x.T.astype(np.float64) @ x
        _, vecs = np.linalg.eigh(gram)             # ascending eigenvalues
        comps = np.ascontiguousarray(vecs[:, ::-1][:, :dim], dtype=np.float32)
        return cls(vocab, idf, comps)

    @staticmethod
    def _tfidf(token_lists, vocab, idf):
        x = np.zeros((len(token_lists), len(vocab)), dtype=np.float32)
        for r, t in enumerate(token_lists):
            for w, c in Counter(t).items():
                j = vocab.get(w)
                if j is not None:
                    x[r, j] = (1 + math.log(c)) * idf[j]
        norms = np.linalg.norm(x, axis=1, keepdims=True)
        np.divide(x, norms, out=x, where=norms > 0)
        return x

    def tfidf(self, texts):
        return self._tfidf([tokenize(t) for t in texts], self.vocab, self.idf)

    def encode(self, texts):
        """Unit-length float32 vectors, shape (n, dim). Text with no known word gives a zero row."""
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for s in range(0, len(texts), 2000):
            out[s:s + 2000] = self.tfidf(texts[s:s + 2000]) @ self.components
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        np.divide(out, norms, out=out, where=norms > 1e-6)
        out[norms[:, 0] <= 1e-6] = 0
        return out

    def save(self, path):
        words = sorted(self.vocab, key=self.vocab.get)
        np.savez(path, words=np.array(words), idf=self.idf, components=self.components)

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        return cls({str(w): i for i, w in enumerate(z["words"])}, z["idf"], z["components"])


# ---------------------------------------------------------------- search

class Searcher:
    def __init__(self, model, index, docs):
        self.model, self.index, self.docs = model, index, docs

    @classmethod
    def build(cls, docs, dim=128, m=16, ef_construction=200):
        import vecdex
        if not docs:
            raise ValueError("no documents to index")
        model = Lsa.fit([doc_text(d) for d in docs], dim=dim)
        vecs = model.encode([doc_text(d) for d in docs])
        keep = np.flatnonzero(np.linalg.norm(vecs, axis=1) > 0)   # cosine is undefined for zero vectors
        docs = [docs[i] for i in keep]
        index = vecdex.HnswIndex(model.dim, "cosine", m=m, ef_construction=ef_construction)
        index.add(np.arange(len(docs), dtype=np.uint64), np.ascontiguousarray(vecs[keep]))
        return cls(model, index, docs)

    def search(self, query, k=10, ef=100):
        """[(name, distance, doc)] nearest first; empty if the query has no word the model knows."""
        q = self.model.encode([query])
        if not q.any():
            return []
        ids, dist = self.index.search(q, k=k, ef=ef)
        return [(self.docs[i]["name"], float(d), self.docs[i]["doc"])
                for i, d in zip(ids[0], dist[0]) if i < len(self.docs)]

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.model.save(directory / "model.npz")
        self.index.save(str(directory / "index.vdx"))
        (directory / "docs.json").write_text(json.dumps(self.docs))

    @classmethod
    def load(cls, directory):
        import vecdex
        directory = Path(directory)
        return cls(Lsa.load(directory / "model.npz"), vecdex.HnswIndex.load(str(directory / "index.vdx")),
                   json.loads((directory / "docs.json").read_text()))


def main(argv):
    cache = Path(__file__).parent / "cache"
    if len(argv) >= 2 and argv[1] == "build":
        docs = stdlib_corpus()
        s = Searcher.build(docs)
        s.save(cache)
        print(f"indexed {len(s.docs)} docstrings into {cache}")
    elif len(argv) >= 3 and argv[1] == "query":
        if not (cache / "index.vdx").exists():
            sys.exit("no index yet: run `python demo/semsearch.py build` first")
        hits = Searcher.load(cache).search(" ".join(argv[2:]), k=8)
        if not hits:
            print("no known words in that query")
        for name, dist, doc in hits:
            print(f"{1 - dist:6.3f}  {name}\n        {doc.splitlines()[0][:90]}")
    else:
        sys.exit("usage: semsearch.py build | semsearch.py query WORDS...")


if __name__ == "__main__":
    main(sys.argv)
