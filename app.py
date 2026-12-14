"""
Streamlit front end for the Regesten similarity search.

Start (from the project folder, after steps 1, 2 and 4 have been run):
    streamlit run app.py

Rule applied before the model is asked: two Regesten can only be similar if
  * date AND place are identical, or
  * one of them is identical and the other one is empty (in either record).
A different date or a different place excludes the record.

Two more checks (sidebar, defaults in config.py):
  * tome check: records of the query's tome are excluded (one tome has no duplicates)
  * name/place check: a hit above the threshold whose persons or places differ from the
    query's (spaCy NER) is not similar
"""
import html
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config as C  # noqa: E402
from common import (EntityChecker, Scorer, clean_text, corpus_tomes, hybrid_search,  # noqa: E402
                    load_corpus, load_index, norm_place, same_tome, tome_of)

DATE_COL = getattr(C, "DATE_COLUMN", "start_date")
PLACE_COL = getattr(C, "LOCATION_COLUMN", "locality_string")
EMPTY_DATES = {"", "0000-00-00", "nan", "none"}

RULE_STRICT = "Date and place must agree (empty counts as unknown)"
RULE_DATE = "Only the date must agree"
RULE_OFF = "No filter, compare with every record"


# ================================================================ normalisation

def norm_date(v) -> str:
    v = str(v).strip()
    return "" if v.lower() in EMPTY_DATES else v




def field_status(values: np.ndarray, q: str):
    """Per record: match (equal, both filled), unknown (one side empty), conflict."""
    unknown = (values == "") | (q == "")
    match = (values == q) & ~unknown
    conflict = ~unknown & ~match
    return match, unknown, conflict


def rule_mask(dates, places, q_date, q_place, mode):
    n = len(dates)
    if mode == RULE_OFF:
        return np.ones(n, bool)
    d_match, _, d_conflict = field_status(dates, q_date)
    if mode == RULE_DATE:
        return d_match
    p_match, _, p_conflict = field_status(places, q_place)
    # no contradiction in either field, and at least one field actually identical
    return ~d_conflict & ~p_conflict & (d_match | p_match)


def status_label(value: str, q: str) -> str:
    if not value or not q:
        return "missing"
    return "same" if value == q else "different"


# ================================================================ loading (cached)

@st.cache_resource(show_spinner="Loading model and search index ...")
def load_everything():
    scorer = Scorer()
    corpus = load_corpus()
    index = load_index()
    if index[0].shape[0] != len(corpus):
        raise RuntimeError("The search index does not match the corpus. Run 04_build_index.py again.")
    dates = corpus[DATE_COL].map(norm_date).values if DATE_COL in corpus else np.full(len(corpus), "")
    places = corpus[PLACE_COL].map(norm_place).values if PLACE_COL in corpus else np.full(len(corpus), "")
    lookup = {}
    for col in ["doc_id"] + [c for c in C.ID_COLUMNS if c in corpus.columns]:
        for i, v in corpus[col].items():
            v = str(v).strip()
            if v and v not in lookup:
                lookup[v] = i
    tomes = corpus_tomes(corpus)
    checker = EntityChecker() if C.ENTITY_CHECK else None
    return scorer, corpus, index, dates.astype(object), places.astype(object), lookup, tomes, checker


# ================================================================ search

def search(text, q_date, q_place, exclude_row, settings, q_tome=""):
    scorer, corpus, index, dates, places, _, tomes, checker = load_everything()
    mask = rule_mask(dates, places, q_date, q_place, settings["rule"])
    if exclude_row is not None:
        mask = mask.copy()
        mask[exclude_row] = False
    if settings["tome_check"] and q_tome:
        mask = mask & ~same_tome(tomes, np.full(len(tomes), q_tome, dtype=object))
    n_allowed = int(mask.sum())
    if n_allowed == 0:
        return None, 0
    emb, char, word, _ = index
    idx, scores, feats = hybrid_search(scorer, [text], emb, char, word, mask=mask)[0]
    thr = settings["threshold"]
    check = np.full(len(idx), "", dtype=object)
    if settings["entity_check"] and checker is not None:
        above = np.where(scores >= thr)[0]
        if len(above):
            check[above] = checker.check_pairs([text] * len(above), corpus.text.values[idx[above]])
    similar = (scores >= thr) & (check == "")
    if not settings["show_all"]:
        idx, scores, feats, check, similar = (x[similar] for x in (idx, scores, feats, check, similar))
    k = settings["top_k"]
    idx, scores, feats, check, similar = idx[:k], scores[:k], feats[:k], check[:k], similar[:k]

    res = pd.DataFrame({
        "score": np.round(scores, 3),
        "similar": np.where(similar, "yes", "no"),
        "check": check,
        "id": corpus.doc_id.values[idx],
        "date": corpus[DATE_COL].values[idx] if DATE_COL in corpus else "",
        "place": corpus[PLACE_COL].map(clean_text).values[idx] if PLACE_COL in corpus else "",
        "date_check": [status_label(dates[i], q_date) for i in idx],
        "place_check": [status_label(places[i], q_place) for i in idx],
        "tome": tomes[idx],
        "summary": [clean_text(t) for t in corpus.text.values[idx]],
        "meaning_similarity": np.round(feats[:, 0], 3),
        "spelling_similarity": np.round(feats[:, 1], 3),
    })
    for extra in ["identifier", "date_string"]:
        if extra in corpus.columns:
            res[extra] = corpus[extra].values[idx]
    return res, n_allowed


# ================================================================ UI helpers

CSS = """
<style>
.block-container {max-width: 960px;}
.regest {font-family: "Source Serif 4", Georgia, "Times New Roman", serif;
         font-size: 1.05rem; line-height: 1.6; color: var(--text-color);}
.meta {color: #5b6472; font-size: 0.9rem;}
.score {display: inline-block; min-width: 3.4rem; text-align: center; padding: 2px 8px;
        border-radius: 4px; font-weight: 600; color: white;}
.score.yes {background: #2b4c7e;} .score.no {background: #9aa3ae;}
.chk-same {color: #2d6a3e;} .chk-missing {color: #8a6d1d;} .chk-different {color: #a33;}
</style>
"""


def show_record(title, rid, date, place, text, tome=""):
    st.markdown(f"**{html.escape(title)}**: `{rid}`")
    st.markdown(f'<div class="meta">Date: {html.escape(str(date) or "–")} &nbsp;&nbsp; '
                f'Place: {html.escape(str(place) or "–")} &nbsp;&nbsp; '
                f'Tome: {html.escape(str(tome) or "–")}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="regest">{html.escape(text) or "<i>(no text)</i>"}</div>',
                unsafe_allow_html=True)


def show_results(res, n_allowed, settings, key):
    if res is None:
        st.warning("No record in the big file passes the date/place rule for this query. "
                   "Choose a looser rule in the sidebar to compare anyway.")
        return
    n_yes = int((res.similar == "yes").sum())
    st.markdown(f"**{n_allowed:,}** records pass the date/place rule. "
                f"**{n_yes}** of them are similar (score above {settings['threshold']:.2f}"
                f"{' and no name/place conflict' if settings['entity_check'] else ''}).")
    if res.empty:
        st.info("Nothing above the threshold. Lower the threshold or tick "
                "'Show records below the threshold' in the sidebar.")
        return

    for _, r in res.iterrows():
        with st.container(border=True):
            c1, c2 = st.columns([1, 6])
            c1.markdown(f'<span class="score {r.similar}">{r.score:.2f}</span>',
                        unsafe_allow_html=True)
            c2.markdown(
                f"`{r.id}`<br><span class='meta'>"
                f"Date {html.escape(str(r.date) or '–')} "
                f"<span class='chk-{r.date_check}'>({r.date_check})</span> &nbsp;&nbsp; "
                f"Place {html.escape(str(r.place) or '–')} "
                f"<span class='chk-{r.place_check}'>({r.place_check})</span> &nbsp;&nbsp; "
                f"Tome {html.escape(str(r.tome) or '–')}</span>",
                unsafe_allow_html=True)
            st.markdown(f'<div class="regest">{html.escape(r.summary)}</div>',
                        unsafe_allow_html=True)
            st.caption(f"Meaning similarity {r.meaning_similarity:.2f} · "
                       f"spelling similarity {r.spelling_similarity:.2f}")
            if r.check:
                st.markdown(f'<span class="chk-different">Not similar: {html.escape(r.check)}</span>',
                            unsafe_allow_html=True)

    st.download_button("Download results as CSV",
                       res.to_csv(index=False).encode("utf-8-sig"),
                       file_name="similar_regesten.csv", mime="text/csv",
                       key=f"download_{key}")
    st.code(", ".join(res.id), language=None)


# ================================================================ page

def main():
    st.set_page_config(page_title="Regesten search", page_icon="📜", layout="centered")
    st.markdown(CSS, unsafe_allow_html=True)
    st.title("Regesten search")

    try:
        scorer, corpus, _, dates, places, lookup, tomes, checker = load_everything()
    except SystemExit as e:           # raised by common.py when files are missing
        st.error(str(e))
        st.stop()
    except Exception as e:
        st.error(f"Could not load model or index: {e}")
        st.stop()

    with st.sidebar:
        st.header("Settings")
        rule = st.radio("Date and place rule", [RULE_STRICT, RULE_DATE, RULE_OFF])
        threshold = st.slider("Similarity threshold", 0.0, 1.0, float(round(scorer.threshold, 2)), 0.01,
                              help="Learned on the validation pairs. Lower = more hits, more false ones.")
        top_k = st.slider("Maximum results", 5, 200, C.TOP_K, 5)
        show_all = st.checkbox("Show records below the threshold")
        tome_check = st.checkbox("Tome check", value=C.TOME_CHECK,
                                 help="Exclude records from the query's tome: one tome has no duplicates.")
        entity_check = st.checkbox("Name/place check", value=C.ENTITY_CHECK and checker is not None,
                                   disabled=checker is None,
                                   help="A hit is not similar if its persons or places differ "
                                        "from the query's (spaCy).")
        st.caption(f"{len(corpus):,} records in the big file · date column `{DATE_COL}` · "
                   f"place column `{PLACE_COL}`")
    settings = {"rule": rule, "threshold": threshold, "top_k": top_k, "show_all": show_all,
                "tome_check": tome_check, "entity_check": entity_check}

    tab_id, tab_text = st.tabs(["Search by ID", "Search by text"])

    # ------------------------------------------------ by id
    with tab_id:
        rid = st.text_input("ID of a record in the big file",
                            placeholder="e.g. 1440-06-05_1_0_13_1_0_8973_1").strip()
        if rid:
            row = lookup.get(rid)
            if row is None:
                hits = corpus.doc_id[corpus.doc_id.str.contains(re.escape(rid), case=False)].head(30)
                if hits.empty:
                    st.error(f"No record with the ID “{rid}”. Check for typos or a missing part of the ID.")
                else:
                    choice = st.selectbox(f"No exact match. {len(hits)} IDs contain “{rid}”:",
                                          ["– choose –"] + hits.tolist())
                    if choice != "– choose –":
                        row = lookup.get(choice)
            if row is not None:
                rec = corpus.iloc[row]
                show_record("Query", rec.doc_id, rec.get(DATE_COL, ""),
                            clean_text(rec.get(PLACE_COL, "")), clean_text(rec.text), tomes[row])
                st.divider()
                if not rec.text:
                    st.warning("This record has no text to compare.")
                else:
                    with st.spinner("Searching ..."):
                        res, n_allowed = search(rec.text, dates[row], places[row], row, settings,
                                                tomes[row])
                    show_results(res, n_allowed, settings, key="id")

    # ------------------------------------------------ by text
    with tab_text:
        text = st.text_area("Regest text", height=150)
        c1, c2, c3 = st.columns([2, 2, 1])
        q_date = c1.text_input("Date (optional)", placeholder="YYYY-MM-DD, as in the big file")
        q_place = c2.text_input("Place (optional)", placeholder="e.g. Wiener Neustadt")
        q_tome_raw = c3.text_input("Tome (optional)", placeholder="e.g. 2 or H. 2").strip()
        q_tome = f"H. {int(q_tome_raw)}" if q_tome_raw.isdigit() else tome_of(q_tome_raw)
        st.caption("The date/place rule only uses what you fill in here. "
                   "With both fields empty, all records are compared.")
        if st.button("Find similar records", type="primary", disabled=not text.strip()):
            s = dict(settings)
            if not q_date.strip() and not q_place.strip():
                s["rule"] = RULE_OFF
            elif s["rule"] == RULE_DATE and not q_date.strip():
                st.info("No date given, so the rule 'Only the date must agree' is not applied.")
                s["rule"] = RULE_OFF
            with st.spinner("Searching ..."):
                res, n_allowed = search(clean_text(text), norm_date(q_date), norm_place(q_place),
                                        None, s, q_tome)
            show_results(res, n_allowed, s, key="text")


if __name__ == "__main__":
    main()
