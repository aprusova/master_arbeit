"""
Central configuration. Change paths / model here, all scripts read from this file.
"""
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# ---------------------------------------------------------------- input files
# The big, un-annotated export (csv / tsv / xlsx / ods). Delimiter is auto-detected.
BIG_FILE = BASE_DIR / "RI_13Hefte (1).csv"
# The annotated pair file: columns id_a, id_b, label (1 = similar, 0 = not), optional note
LABELS_FILE = BASE_DIR / "daten_bereinigt.ods"

# ---------------------------------------------------------------- output dirs
WORK_DIR = BASE_DIR / "work"            # prepared data, splits, index
MODEL_DIR = BASE_DIR / "models" / "regest-sbert"
REPORT_DIR = BASE_DIR / "reports"

# ---------------------------------------------------------------- columns
# Columns of the big file that may contain the ids used in the pair file.
# If an id is not found here, 01_prepare_data.py scans ALL columns and tells you where it is.
ID_COLUMNS = ["persistent_identifier", "urn", "exchange_identifier"]
# Canonical id that the search prints (first non-empty of these is used)
PRIMARY_ID_COLUMNS = ["persistent_identifier", "urn", "exchange_identifier", "identifier"]

# Which columns form the text that is compared. "summary" is the Regest text.
# You can add e.g. "locality_string" or "incipit", but then the text you paste into
# the search should contain comparable information.
TEXT_FIELDS = ["summary"]

# Columns shown in search results
DISPLAY_FIELDS = ["identifier", "date_string", "locality_string", "summary"]
DATE_COLUMN = "start_date"              # used for optional --date-from / --date-to filters
LOCATION_COLUMN = "locality_string"     # used by the date/place rule (app, 07, 08)

# Pairs whose note column contains one of these strings are dropped from training
DROP_NOTES_CONTAINING = ["nicht sicher"]

# ---------------------------------------------------------------- model
# Multilingual (incl. German) sentence embedding model used as starting point.
# Alternatives: "deutsche-telekom/gbert-large-paraphrase-cosine" (better German, larger/slower),
#               "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2" (fast, for CPU)
BASE_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
MAX_SEQ_LENGTH = 256

# ---------------------------------------------------------------- model hosting (deploy)
# The fine-tuned model (model.safetensors, 1.1 GB) is too big for GitHub, so it lives on the
# Hugging Face Hub and is downloaded once at app start. The small files (tfidf.joblib,
# combiner.joblib, similarity_meta.json) stay in models/regest-sbert/ in this repo.
# Order: 1) models/regest-sbert/ if it contains model.safetensors, 2) the folder in the
# environment variable REGEST_MODEL_DIR, 3) download MODEL_REPO from the Hub.
# For a private repo, add HF_TOKEN to the Streamlit secrets (or as an environment variable).
MODEL_REPO = "YOUR_HF_USERNAME/regest-sbert"
MODEL_REVISION = "main"                 # better: the commit hash of the upload, so it never changes

# ---------------------------------------------------------------- training
SEED = 42
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15
EPOCHS = 5
BATCH_SIZE = 16
LEARNING_RATE = 2e-5
WARMUP_RATIO = 0.1

# ---------------------------------------------------------------- search
TOP_K = 20              # results printed
CANDIDATES = 200        # candidates per retriever before re-scoring
ENCODE_BATCH_SIZE = 64

# ---------------------------------------------------------------- extra checks on matches
# Tome check: one tome (Heft) never contains duplicates, so two records of the same tome are
# never similar. The tome is read from the name ("[RI XIII] H. 2 n. 71") or the id
# ("1458-10-23_1_0_13_2_0_9199_71", 5th part). Records without a tome are not checked.
TOME_CHECK = True
TOME_ID_COLUMNS = ["identifier", "doc_id", "persistent_identifier", "urn"]

# Name/place check (spaCy NER): a pair that scores above the threshold is rejected when
# the two Regesten mention different persons or different places.
ENTITY_CHECK = True
SPACY_MODEL = "de_core_news_lg"         # python -m spacy download de_core_news_lg
ENTITY_LABELS = {"PER": "names", "LOC": "places"}
# "disjoint":  both texts mention names (places) and not a single one is shared -> different
# "symmetric": each text mentions a name (place) the other one does not -> different
#              (stricter, rejects more pairs, also those where one Regest is just longer)
ENTITY_MODE = "disjoint"
ENTITY_FUZZY = 85                       # 0-100, spelling similarity for two names to count as the same
# Places match when they share one word ("Klosters Ettal" = "Benediktinerkloster Ettal",
# "Landgericht zu Nürnberg" = "Nürnberg"); names must agree as a whole ("Johann" matches
# "Johann von Nassau", but "Johann von Nassau" does not match "Albrecht von Nassau").
ENTITY_WORD_MATCH = ["LOC"]
ENTITY_PROPER_NOUNS_ONLY = True         # ignore entities without a proper noun (spaCy tag NE)
ENTITY_MIN_LENGTH = 3                   # shorter entities (abbreviations like "Kg.", "F.") are ignored
# Words that spaCy wrongly tags as names/places in Regesten, and titles stripped from entities
ENTITY_IGNORE = ["reich", "reiches", "reichs", "heiliges reich", "kammergericht", "landgericht",
                 "hofgericht", "türken", "christenheit", "deutschland", "kop", "transsumpt",
                 "amtleute", "eiden", "prozeßurteil", "friedensdauer", "knappengeld", "bänne",
                 "urk", "jacobi", "michaelis", "martini", "georgii", "lichtmeß"]
ENTITY_TITLES = ["k", "kg", "kgg", "ks", "kf", "kff", "gf", "gff", "bf", "bff", "ebf", "ebff",
                 "hzg", "hzgg", "mgf", "mgff", "lgf", "lgff", "pfgf", "pfgff", "kgn", "ksn",
                 "stadt", "städte", "kaiser", "könig", "kurfürst", "graf", "grafen", "bischof",
                 "erzbischof", "herzog", "markgraf", "landgraf", "pfalzgraf", "kardinal", "papst",
                 "abt", "propst", "bürgermeister", "rat", "von", "zu", "der", "die", "den", "dem",
                 "des", "und", "in", "im", "am", "auf", "uff", "d", "j", "ä", "ehz", "hz", "hzm",
                 "st", "sankt", "kloster", "benediktinerkloster", "zisterzienserkloster", "stift",
                 "erzstift", "bistum", "erzbistum", "herzogtum", "königreich", "kaisertum",
                 "markgrafschaft", "grafschaft", "gft", "burggrafentum", "landgrafschaft",
                 "fürstentum", "schloß", "schloss", "burg", "herrschaft", "land", "landgericht",
                 "hofgericht", "reichsstadt", "reichs"]
# Lists are compared after removing endings (Klosters -> Kloster), so one form is enough.
