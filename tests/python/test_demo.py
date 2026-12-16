import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "demo"))
import semsearch as ss  # noqa: E402


def test_tokenize_splits_identifiers_and_drops_stopwords():
    toks = ss.tokenize("parseCommandLine and read_files")
    assert "and" not in toks
    assert toks[:3] == ["parse", "command", "line"] and "read" in toks and "file" in toks
    assert ss.tokenize("") == [] and ss.tokenize("12 + 34") == []


def test_stem_keeps_short_words():
    assert ss.stem("sing") == "sing" and ss.stem("reading") == "read" and ss.stem("is") == "is"


SRC = '''"""Module about parsing things quickly and well."""
def public(x):
    """Return the square of a number, for testing purposes."""
def _private(x):
    """Private helpers must not be indexed at all, whatever they say."""
def short(x):
    """Too short."""
class Box:
    """A container class that holds one value for you."""
    def open(self):
        """Open the box and return whatever value it holds."""
    def _hidden(self):
        """Hidden method with a long enough docstring to count."""
'''


def test_extract_docs_public_only_with_qualified_names():
    names = [n for n, _ in ss.extract_docs(SRC, "pkg.mod")]
    assert names == ["pkg.mod", "pkg.mod.public", "pkg.mod.Box", "pkg.mod.Box.open"]


def test_extract_docs_survives_bad_source():
    assert list(ss.extract_docs("def (:", "m")) == []


def test_stdlib_corpus_skips_private_tests_and_non_python(tmp_path):
    (tmp_path / "good.py").write_text(SRC)
    (tmp_path / "_hidden.py").write_text(SRC)
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "__init__.py").write_text(SRC)
    (tmp_path / "test").mkdir()
    (tmp_path / "test" / "t.py").write_text(SRC)
    (tmp_path / "dist-packages").mkdir()
    (tmp_path / "dist-packages" / "x.py").write_text(SRC)
    (tmp_path / "bad.py").write_bytes(b"\xff\xfe\x00 not utf8")
    (tmp_path / "notes.txt").write_text("hello")
    top = {d["name"].split(".")[0] for d in ss.stdlib_corpus(tmp_path)}
    assert top == {"good", "pkg"}


def toy_docs():
    themes = {
        "network": "socket connection server client port address host packet network request",
        "files": "file path directory read write open close folder disk filename",
        "math": "number integer float sum product square root decimal fraction arithmetic",
    }
    rng = np.random.default_rng(0)
    docs = []
    for theme, text in themes.items():
        words = text.split()
        for i in range(30):
            picked = rng.choice(words, size=6, replace=False)
            docs.append({"name": f"{theme}.item{i}", "doc": " ".join(picked) + " helper"})
    return docs


def test_lsa_encode_is_unit_length_and_zero_for_unknown_words():
    texts = [ss.doc_text(d) for d in toy_docs()]
    m = ss.Lsa.fit(texts, dim=8, min_df=2)
    v = m.encode(texts[:5] + ["zzzz qqqq"])
    assert v.shape == (6, 8) and v.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(v[:5], axis=1), 1, atol=1e-5)
    assert not v[5].any()


def test_lsa_places_same_theme_closer():
    docs = toy_docs()
    m = ss.Lsa.fit([ss.doc_text(d) for d in docs], dim=6, min_df=2)
    # "directory" and "folder" never co-occur in a query with "disk", but they share documents.
    q = m.encode(["folder"])[0]
    sims = m.encode([ss.doc_text(d) for d in docs]) @ q
    assert sims[30:60].mean() > sims[:30].mean() + 0.2 and sims[30:60].mean() > sims[60:].mean() + 0.2


def test_lsa_latent_link_between_words_that_never_share_a_document():
    # 'alpha' and 'beta' never occur together, but both co-occur with 'gamma'; 'omega' docs are unrelated.
    docs = ([{"name": f"a.{i}", "doc": "alpha gamma delta"} for i in range(10)]
            + [{"name": f"b.{i}", "doc": "beta gamma delta"} for i in range(10)]
            + [{"name": f"o.{i}", "doc": "omega sigma kappa"} for i in range(10)])
    texts = [ss.doc_text(d) for d in docs]
    m = ss.Lsa.fit(texts, dim=2, min_df=2)
    sims = m.encode(texts) @ m.encode(["alpha"])[0]
    assert sims[10:20].mean() > sims[20:].mean() + 0.3
    # exact keyword matching would give the beta documents a score of exactly zero
    assert (m.tfidf(texts[10:20]) @ m.tfidf(["alpha"])[0]).max() == 0


def test_build_rejects_empty_corpus_and_long_docs_are_truncated():
    pytest.importorskip("vecdex")
    with pytest.raises(ValueError):
        ss.Searcher.build([])
    long = '"""' + "word " * 600 + '"""'
    (_, doc), = ss.extract_docs(long, "m")
    assert len(doc) == 1200


def test_real_stdlib_corpus_is_nonempty():
    names = {d["name"] for d in ss.stdlib_corpus()}
    assert len(names) > 1000 and "argparse" in names


def test_lsa_rejects_tiny_corpus_and_roundtrips(tmp_path):
    with pytest.raises(ValueError):
        ss.Lsa.fit(["one"], min_df=3)
    texts = [ss.doc_text(d) for d in toy_docs()]
    m = ss.Lsa.fit(texts, dim=8, min_df=2)
    m.save(tmp_path / "m.npz")
    m2 = ss.Lsa.load(tmp_path / "m.npz")
    np.testing.assert_array_equal(m.encode(texts[:3]), m2.encode(texts[:3]))


def test_search_finds_theme_and_survives_save_load(tmp_path):
    pytest.importorskip("vecdex")
    docs = toy_docs()
    s = ss.Searcher.build(docs, dim=8)
    hits = s.search("socket server", k=5)
    assert len(hits) == 5 and all(h[0].startswith("network.") for h in hits)
    assert [h[1] for h in hits] == sorted(h[1] for h in hits)
    s.save(tmp_path)
    s2 = ss.Searcher.load(tmp_path)
    assert [h[0] for h in s2.search("socket server", k=5)] == [h[0] for h in hits]
    assert s.search("zzzz") == []


def test_search_k_larger_than_corpus():
    pytest.importorskip("vecdex")
    s = ss.Searcher.build(toy_docs(), dim=4)
    assert len(s.search("file", k=200)) == len(s.docs)


def test_docs_without_known_words_are_not_indexed():
    pytest.importorskip("vecdex")
    docs = toy_docs() + [{"name": "odd.thing", "doc": "xyzzy plugh"}]
    s = ss.Searcher.build(docs, dim=8)
    assert all(d["name"] != "odd.thing" for d in s.docs)
