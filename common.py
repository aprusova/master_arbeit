"""
Shared helpers: loading files, text cleaning, feature computation, the Scorer used by
training, testing and search.
"""
from __future__ import annotations

import html
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd

import config as C

# ============================================================== file loading

def _detect_delimiter(path: Path) -> str:
    with open(path, "r", encoding="utf-8-sig", errors="replace") as f:
        header = f.readline()
    counts = {d: header.count(d) for d in ["\t", ";", ","]}
    return max(counts, key=counts.get)


def read_table(path: Path | str) -> pd.DataFrame:
    """Read csv/tsv/xlsx/ods/parquet as strings; empty cells become ''."""
    path = Path(path)
    suf = path.suffix.lower()
    if suf in {".ods"}:
        df = pd.read_excel(path, engine="odf", dtype=str)
    elif suf in {".xlsx", ".xlsm", ".xls"}:
        df = pd.read_excel(path, dtype=str)
    elif suf == ".parquet":
        df = pd.read_parquet(path).astype(str)
    else:
        sep = _detect_delimiter(path)
        df = pd.read_csv(path, sep=sep, dtype=str, keep_default_na=False,
                         encoding="utf-8-sig", on_bad_lines="warn")
    df.columns = [str(c).strip() for c in df.columns]
    return df.fillna("")


# ============================================================== text cleaning

_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\s+")


def clean_text(s) -> str:
    """Strip HTML/link markup, unescape entities, normalise whitespace."""
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return ""
    s = html.unescape(str(s))
    s = _TAG_RE.sub(" ", s)
    s = s.replace("\u00a0", " ")
    return _WS_RE.sub(" ", s).strip()


def build_text(row: pd.Series | dict, fields=None) -> str:
    fields = fields or C.TEXT_FIELDS
    parts = [clean_text(row.get(f, "")) for f in fields]
    return " | ".join(p for p in parts if p)


def canonical_id(row: pd.Series) -> str:
    for col in C.PRIMARY_ID_COLUMNS:
        v = str(row.get(col, "")).strip()
        if v:
            return v
    return ""


# ============================================================== corpus

CORPUS_PATH = C.WORK_DIR / "corpus.pkl"


def load_corpus() -> pd.DataFrame:
    if not CORPUS_PATH.exists():
        raise SystemExit(f"{CORPUS_PATH} not found - run 01_prepare_data.py first.")
    return pd.read_pickle(CORPUS_PATH)


# ============================================================== metrics

def best_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    """Threshold maximising F1 (ties -> higher threshold)."""
    order = np.unique(scores)
    best_t, best_f1 = 0.5, -1.0
    for t in order:
        pred = scores >= t
        tp = np.sum(pred & (labels == 1))
        fp = np.sum(pred & (labels == 0))
        fn = np.sum(~pred & (labels == 1))
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        if f1 >= best_f1:
            best_f1, best_t = f1, float(t)
    return best_t


def classification_report(scores, labels, threshold) -> dict:
    from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                                 precision_score, recall_score, roc_auc_score)
    scores, labels = np.asarray(scores), np.asarray(labels).astype(int)
    pred = (scores >= threshold).astype(int)
    out = {
        "threshold": round(float(threshold), 4),
        "accuracy": accuracy_score(labels, pred),
        "precision": precision_score(labels, pred, zero_division=0),
        "recall": recall_score(labels, pred, zero_division=0),
        "f1": f1_score(labels, pred, zero_division=0),
    }
    if len(set(labels)) == 2:
        out["roc_auc"] = roc_auc_score(labels, scores)
        out["avg_precision"] = average_precision_score(labels, scores)
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}


# ============================================================== scorer

FEATURE_NAMES = ["emb_cos", "char_tfidf_cos", "word_tfidf_cos"]
TFIDF_PATH = C.MODEL_DIR / "tfidf.joblib"
COMBINER_PATH = C.MODEL_DIR / "combiner.joblib"
META_PATH = C.MODEL_DIR / "similarity_meta.json"


def fit_tfidf(texts: list[str]):
    """Character n-grams catch historical spelling variants (Pfund/phunt, Hall/Haller ...)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    min_df = 2 if len(texts) > 1000 else 1
    char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), lowercase=True,
                               sublinear_tf=True, min_df=min_df, dtype=np.float32)
    word_vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), lowercase=True,
                               sublinear_tf=True, min_df=min_df, dtype=np.float32,
                               token_pattern=r"(?u)\b\w\w+\b")
    char_vec.fit(texts)
    word_vec.fit(texts)
    return {"char": char_vec, "word": word_vec}


def rowwise_cos(A, B) -> np.ndarray:
    """Row-wise cosine for L2-normalised dense or sparse matrices."""
    if hasattr(A, "multiply"):
        return np.asarray(A.multiply(B).sum(axis=1)).ravel()
    return np.sum(A * B, axis=1)


def _hf_token() -> str | None:
    """HF_TOKEN from the Streamlit secrets, else from the environment (None = public repo)."""
    try:
        import streamlit as st
        if "HF_TOKEN" in st.secrets:
            return st.secrets["HF_TOKEN"]
    except Exception:                       # no secrets file, or not running in Streamlit
        pass
    return os.environ.get("HF_TOKEN") or None


def resolve_model_path() -> str:
    """Local folder with the embedding model, downloading it from the Hub if needed."""
    if (C.MODEL_DIR / "model.safetensors").exists():
        return str(C.MODEL_DIR)
    if os.environ.get("REGEST_MODEL_DIR"):
        return os.environ["REGEST_MODEL_DIR"]
    from huggingface_hub import snapshot_download
    return snapshot_download(C.MODEL_REPO, revision=C.MODEL_REVISION, token=_hf_token(),
                             ignore_patterns=["*.bak", "training_log.json", "*.joblib"])


class Scorer:
    """Loads the fine-tuned embedding model + TF-IDF + combiner and scores pairs."""

    def __init__(self, model_path: str | Path | None = None, load_combiner=True):
        from sentence_transformers import SentenceTransformer
        import joblib
        model_path = str(model_path or resolve_model_path())
        self.model = SentenceTransformer(model_path)
        self.model.max_seq_length = C.MAX_SEQ_LENGTH
        self.tfidf = joblib.load(TFIDF_PATH) if TFIDF_PATH.exists() else None
        self.combiner = None
        self.meta = {}
        if load_combiner and COMBINER_PATH.exists():
            self.combiner = joblib.load(COMBINER_PATH)
        if META_PATH.exists():
            self.meta = json.loads(META_PATH.read_text(encoding="utf-8"))

    # -- encoders
    def encode(self, texts, show_progress=False) -> np.ndarray:
        return self.model.encode(list(texts), batch_size=C.ENCODE_BATCH_SIZE,
                                 normalize_embeddings=True, convert_to_numpy=True,
                                 show_progress_bar=show_progress).astype(np.float32)

    def tfidf_char(self, texts):
        return self.tfidf["char"].transform(list(texts))

    def tfidf_word(self, texts):
        return self.tfidf["word"].transform(list(texts))

    # -- features
    def pair_features(self, texts_a, texts_b) -> np.ndarray:
        ea, eb = self.encode(texts_a), self.encode(texts_b)
        f = [rowwise_cos(ea, eb)]
        if self.tfidf is not None:
            f.append(rowwise_cos(self.tfidf_char(texts_a), self.tfidf_char(texts_b)))
            f.append(rowwise_cos(self.tfidf_word(texts_a), self.tfidf_word(texts_b)))
        return np.column_stack(f)

    def probability(self, features: np.ndarray) -> np.ndarray:
        """Final similarity score in [0,1]. Falls back to cosine if no combiner."""
        if self.combiner is None:
            return features[:, 0]
        # Same result as combiner.predict_proba(features)[:, 1], computed by hand so that
        # a combiner saved with one scikit-learn version also works with another one.
        z = features @ self.combiner.coef_[0] + self.combiner.intercept_[0]
        return 1.0 / (1.0 + np.exp(-z))

    @property
    def threshold(self) -> float:
        return float(self.meta.get("threshold", 0.5))


# ============================================================== index (for search / retrieval test)

INDEX_DIR = C.WORK_DIR / "index"


def load_index():
    import scipy.sparse as sp
    emb_path = INDEX_DIR / "embeddings.npy"
    if not emb_path.exists():
        raise SystemExit("Search index not found - run 04_build_index.py first.")
    info = json.loads((INDEX_DIR / "index_meta.json").read_text(encoding="utf-8"))
    emb = np.load(emb_path, mmap_mode="r")
    char = sp.load_npz(INDEX_DIR / "tfidf_char.npz")
    word = sp.load_npz(INDEX_DIR / "tfidf_word.npz")
    return emb, char, word, info


def hybrid_search(scorer: Scorer, query_texts: list[str], emb, char, word,
                  n_candidates=C.CANDIDATES, mask: np.ndarray | None = None):
    """
    For every query: take the top-N candidates by embedding AND by char-TF-IDF,
    re-score the union with the learned combiner. Returns list of (indices, scores, features).
    """
    results = []
    emb = np.asarray(emb)
    for start in range(0, len(query_texts), 32):          # chunk to keep memory low
        chunk = query_texts[start:start + 32]
        q_emb = scorer.encode(chunk)
        q_char = scorer.tfidf_char(chunk)
        q_word = scorer.tfidf_word(chunk)
        emb_sims = q_emb @ emb.T                           # (q, N)
        char_sims = (q_char @ char.T).toarray()            # (q, N)
        for i in range(len(chunk)):
            es, cs = emb_sims[i].copy(), char_sims[i].copy()
            if mask is not None:
                es[~mask] = -np.inf
                cs[~mask] = -np.inf
            k = min(n_candidates, len(es))
            cand = np.union1d(np.argpartition(-es, k - 1)[:k],
                              np.argpartition(-cs, k - 1)[:k])
            if mask is not None:
                cand = cand[mask[cand]]
            ws = np.asarray(word[cand] @ q_word[i].T.toarray()).ravel()
            feats = np.column_stack([emb_sims[i][cand], char_sims[i][cand], ws])
            scores = scorer.probability(feats)
            order = np.argsort(-scores)
            results.append((cand[order], scores[order], feats[order]))
    return results


# ============================================================== date / place rule
# Same rule as in app.py: two records can only be similar if date AND place agree, or one
# of them agrees and the other is empty in at least one record. A difference excludes them.

EMPTY_DATES = {"", "0000-00-00", "nan", "none"}


def norm_date(v) -> str:
    v = str(v).strip()
    return "" if v.lower() in EMPTY_DATES else v


_FOOTNOTE_RE = re.compile(r"<sup>.*?</sup>", re.IGNORECASE | re.DOTALL)
UNKNOWN_PLACES = {"o o"}            # "o. O." = ohne Ort


def norm_place(v) -> str:
    """'[Wiener-Neustadt]' and 'Wiener Neustadt' count as the same place.

    Footnote marks ('[Nürnberg]<sup>1</sup>') are dropped, so that place equals
    'Nürnberg'. Unknown places ('o. O.', '[-]', '–') become empty, i.e. "not known",
    instead of a value that two unrelated records could share.
    """
    v = _FOOTNOTE_RE.sub(" ", "" if v is None else str(v))
    v = clean_text(v).lower()
    v = re.sub(r"[\[\]\(\)\?]", "", v)
    v = re.sub(r"[-–—−,.;:/]+", " ", v)
    # callers often pass text that clean_text already stripped of tags, which turns
    # '[Nürnberg]<sup>1</sup>' into '[Nürnberg] 1': drop such free-standing numbers too
    # (no place name in the export contains a number of its own)
    v = re.sub(r"\b\d+\b", " ", v)
    v = re.sub(r"\s+", " ", v).strip()
    if v in UNKNOWN_PLACES or not re.search(r"[^\W\d_]", v):
        return ""
    return v


def encode_field(values) -> np.ndarray:
    """Normalised strings -> integer codes, 0 = empty. Makes the rule fast for many pairs."""
    codes, seen = np.zeros(len(values), dtype=np.int64), {}
    for i, v in enumerate(values):
        if v:
            codes[i] = seen.setdefault(v, len(seen) + 1)
    return codes


def pair_rule(d_a, p_a, d_b, p_b, mode="strict", t_a=None, t_b=None) -> np.ndarray:
    """Vectorised rule on integer codes (broadcasting works, e.g. (n,1) against (1,N)).
    With tome codes t_a / t_b, pairs from the same tome are excluded as well."""
    d_unknown, p_unknown = (d_a == 0) | (d_b == 0), (p_a == 0) | (p_b == 0)
    d_match, p_match = (d_a == d_b) & ~d_unknown, (p_a == p_b) & ~p_unknown
    if mode == "none":
        ok = np.ones(np.broadcast(d_a, d_b).shape, bool)
    elif mode == "date":
        ok = d_match
    else:
        d_conflict, p_conflict = ~d_unknown & ~d_match, ~p_unknown & ~p_match
        ok = ~d_conflict & ~p_conflict & (d_match | p_match)
    if t_a is not None:
        ok = ok & ~same_tome(t_a, t_b)
    return ok


# ============================================================== tome check
# One tome (Heft) never contains duplicates. The tome comes from the name
# "[RI XIII] H. 2 n. 71" / "[RI XIII] Suppl. 1 n. 3" or from the 5th part of the id
# "1458-10-23_1_0_13_2_0_9199_71". Records without a tome are never excluded.

_TOME_NAME_RE = re.compile(r"\b(H|Suppl)\.\s*(\d+)")
_TOME_ID_RE = re.compile(r"^\d{4}-\d{2}-\d{2}_\d+_\d+_\d+_(\d+)_(\d+)_")


def tome_of(*values) -> str:
    """First tome found in the given names/ids, '' if none has one."""
    for v in values:
        v = str(v).strip()
        m = _TOME_NAME_RE.search(v)
        if m:
            return f"{m[1]}. {int(m[2])}"
        m = _TOME_ID_RE.match(v)
        if m and int(m[1]):
            return f"H. {int(m[1])}"
        if m and int(m[2]):                 # tome 0 + 6th part: supplement volumes
            return f"Suppl. id {int(m[2])}"
    return ""


def corpus_tomes(corpus: pd.DataFrame) -> np.ndarray:
    cols = [c for c in C.TOME_ID_COLUMNS if c in corpus.columns]
    return np.array([tome_of(*vals) for vals in zip(*(corpus[c].values for c in cols))],
                    dtype=object)


def same_tome(t_a, t_b) -> np.ndarray:
    """True where both tomes are known (code > 0, or non-empty string) and equal."""
    t_a, t_b = np.asarray(t_a), np.asarray(t_b)
    known = t_a != 0 if t_a.dtype.kind in "iu" else t_a != ""
    return known & (t_a == t_b)


# ============================================================== name/place check (spaCy)
# Applied only to pairs that already count as similar: if both Regesten mention persons
# (places) but the persons (places) are different, the pair is rejected.

ENTITY_CACHE_PATH = C.WORK_DIR / "entities.pkl"
_ENT_SPLIT_RE = re.compile(r"[\s.,;:/()\[\]'\"„“”-]+")
_ENT_ROMAN_RE = re.compile(r"\([^)]*\)?")
_ENT_SUFFIXES = ("ern", "ers", "er", "es", "en", "s")
_SAINT_WORDS = {"sant", "sand", "sannt", "sankt", "sanct", "sancti", "sancte", "st", "s", "hl"}


def _is_feast_day(doc, ent) -> bool:
    """'sannt Martins tag', 'Michahelis' + 'tag': saints in date formulas are not persons."""
    after = doc[ent.end].lower_ if ent.end < len(doc) else ""
    before = doc[ent.start - 1].lower_.rstrip(".") if ent.start > 0 else ""
    return after.startswith("tag") or before in _SAINT_WORDS or ent.text.lower().endswith("tag")


def _stem(tok: str) -> str:
    """Frankfurter -> frankfurt, Johanns -> johann (only longer words)."""
    for suf in _ENT_SUFFIXES:
        if len(tok) - len(suf) >= 4 and tok.endswith(suf):
            return tok[:-len(suf)]
    return tok


class EntityChecker:
    """Finds persons and places with spaCy and decides whether two Regesten differ in them.
    Raw entities are cached per text in work/entities.pkl (04_build_index.py fills it)."""

    def __init__(self, model: str | None = None):
        self.model_name = model or C.SPACY_MODEL
        self._nlp = None
        self.cache: dict[str, list] = {}
        self._dirty = False
        if ENTITY_CACHE_PATH.exists():
            stored = pd.read_pickle(ENTITY_CACHE_PATH)
            if stored.get("model") == self.model_name and stored.get("version") == 4:
                self.cache = stored["entities"]
        self.labels = dict(C.ENTITY_LABELS)
        self.ignore = {" ".join(_stem(t) for t in s.split()) for s in C.ENTITY_IGNORE}
        self.titles = {_stem(t) for t in C.ENTITY_TITLES}
        self.word_match = set(getattr(C, "ENTITY_WORD_MATCH", []))

    @property
    def nlp(self):
        if self._nlp is None:
            import spacy
            try:
                nlp = spacy.load(self.model_name)
            except OSError:
                raise SystemExit(f"spaCy model '{self.model_name}' missing - run: "
                                 f"python -m spacy download {self.model_name}")
            keep = {"tok2vec", "ner", "tagger"}           # tagger: proper noun (NE) or not
            nlp.select_pipes(enable=[p for p in nlp.pipe_names if p in keep])
            self._nlp = nlp
        return self._nlp

    @staticmethod
    def _key(text: str) -> str:
        import hashlib
        return hashlib.md5(text.encode("utf-8")).hexdigest()

    # -- extraction
    def raw_entities(self, texts, show_progress=False) -> list[list]:
        """[(entity text, label, proper noun and not a feast day), ...] per text (all labels);
        runs spaCy only for texts not in the cache."""
        texts = [str(t) for t in texts]
        keys = [self._key(t) for t in texts]
        todo = {k: t for k, t in zip(keys, texts) if k not in self.cache}
        if todo:
            items = list(todo.items())
            n = len(items)
            for i, doc in enumerate(self.nlp.pipe((t for _, t in items), batch_size=64)):
                # all labels are kept, so ENTITY_LABELS can change without re-running spaCy
                self.cache[items[i][0]] = [(e.text, e.label_, any(t.tag_ == "NE" for t in e)
                                            and not _is_feast_day(doc, e)) for e in doc.ents]
                if show_progress and (i + 1) % 1000 == 0:
                    print(f"  entities: {i + 1:,}/{n:,}", flush=True)
            self._dirty = True
        return [self.cache[k] for k in keys]

    def normalise(self, name: str) -> str:
        """'Friedrich (II.) von Brandenburg' -> 'friedrich brandenburg'; '' if nothing is left."""
        name = _ENT_ROMAN_RE.sub(" ", clean_text(name).lower())
        toks = [_stem(t) for t in _ENT_SPLIT_RE.split(name) if t and not t.isdigit()]
        toks = [t for t in toks if t not in self.titles and len(t) >= C.ENTITY_MIN_LENGTH]
        norm = " ".join(toks)
        return "" if not norm or norm in self.ignore else norm

    def entities(self, texts, show_progress=False) -> list[dict]:
        """{label: {normalised: original}} per text."""
        out = []
        for ents in self.raw_entities(texts, show_progress):
            d = {lab: {} for lab in self.labels}
            for txt, lab, proper in ents:
                # quoted source text ('liechtmeß') and common nouns ('Hofrichtern') are not names
                if lab not in d or not txt[:1].isupper() or (C.ENTITY_PROPER_NOUNS_ONLY and not proper):
                    continue
                norm = self.normalise(txt)
                if norm:
                    d[lab].setdefault(norm, clean_text(txt))
            out.append(d)
        return out

    # -- comparison
    @staticmethod
    def _same(a: str, b: str, word_match=False) -> bool:
        from rapidfuzz import fuzz
        if a == b:
            return True
        if word_match:
            return any(fuzz.ratio(x, y) >= C.ENTITY_FUZZY for x in a.split() for y in b.split())
        return fuzz.token_set_ratio(a, b) >= C.ENTITY_FUZZY

    def explain(self, ea: dict, eb: dict) -> dict:
        """{label: (shared, only in a, only in b)} with the original spellings."""
        out = {}
        for lab in self.labels:
            a, b = ea.get(lab, {}), eb.get(lab, {})
            wm = lab in self.word_match
            shared = [a[x] for x in a if any(self._same(x, y, wm) for y in b)]
            only_a = [a[x] for x in a if not any(self._same(x, y, wm) for y in b)]
            only_b = [b[y] for y in b if not any(self._same(x, y, wm) for x in a)]
            out[lab] = (shared, only_a, only_b)
        return out

    def compare(self, ea: dict, eb: dict, mode: str | None = None) -> str:
        """'' if no conflict, otherwise the reason, e.g. 'places differ: Lindau ≠ Nürnberg'."""
        mode = mode or C.ENTITY_MODE
        reasons = []
        for lab, (shared, only_a, only_b) in self.explain(ea, eb).items():
            if not ea.get(lab) or not eb.get(lab):
                continue                                   # nothing to compare
            if mode == "symmetric":
                differ = bool(only_a) and bool(only_b)
            else:
                differ = not shared                        # not one shared
            if differ:
                reasons.append(f"{self.labels[lab]} differ: {', '.join(only_a[:3])} ≠ "
                               f"{', '.join(only_b[:3])}")
        return "; ".join(reasons)

    def describe(self, ea: dict, eb: dict, name_a="A", name_b="B") -> str:
        """Readable list of the recognised names/places of a pair, e.g.
        'places: shared Salzburg; only A: Wien | names: none found'."""
        parts = []
        for lab, (shared, only_a, only_b) in self.explain(ea, eb).items():
            bits = [f"shared {', '.join(shared)}" if shared else "",
                    f"only {name_a}: {', '.join(only_a)}" if only_a else "",
                    f"only {name_b}: {', '.join(only_b)}" if only_b else ""]
            bits = "; ".join(x for x in bits if x)
            parts.append(f"{self.labels[lab]}: {bits or 'none found'}")
        return " | ".join(parts)

    def check_pairs(self, texts_a, texts_b, mode=None, show_progress=False) -> np.ndarray:
        """Reason per pair ('' = names and places do not contradict)."""
        texts_a, texts_b = list(texts_a), list(texts_b)
        uniq = list(dict.fromkeys(texts_a + texts_b))
        ents = dict(zip(uniq, self.entities(uniq, show_progress)))
        return np.array([self.compare(ents[a], ents[b], mode) for a, b in zip(texts_a, texts_b)],
                        dtype=object)

    def save(self):
        if self._dirty:
            C.WORK_DIR.mkdir(parents=True, exist_ok=True)
            pd.to_pickle({"model": self.model_name, "version": 4, "entities": self.cache},
                         ENTITY_CACHE_PATH)
            self._dirty = False