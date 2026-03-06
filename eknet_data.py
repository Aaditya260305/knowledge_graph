"""
Data Loading & Preprocessing for EKNet
Handles: Real-or-Fake (Kaggle) & Fake News Detection (Kaggle) datasets
"""

import os
import re
import json
import string
import time
from typing import List, Tuple, Dict, Optional
from collections import Counter
from math import log

import numpy as np
import pandas as pd
import requests

import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split

# ── spaCy for NER (entity extraction) ──────────────────────────────────────
try:
    import spacy
    NLP = spacy.load("en_core_web_sm")
    SPACY_AVAILABLE = True
except Exception:
    SPACY_AVAILABLE = False
    print("[WARNING] spaCy not available – using simple regex NER fallback.")


# ────────────────────────────────────────────────────────────────────────────
# VOCABULARY
# ────────────────────────────────────────────────────────────────────────────
class Vocabulary:
    PAD, UNK, BOS, EOS = 0, 1, 2, 3
    SPECIAL = ['<PAD>', '<UNK>', '<BOS>', '<EOS>']

    def __init__(self, max_size: int = 30000):
        self.max_size = max_size
        self.word2idx: Dict[str, int] = {}
        self.idx2word: List[str] = []
        self._reset()

    def _reset(self):
        self.word2idx = {w: i for i, w in enumerate(self.SPECIAL)}
        self.idx2word = list(self.SPECIAL)

    def build(self, texts: List[str], min_freq: int = 2):
        counter: Counter = Counter()
        for text in texts:
            for tok in self._tokenize(text):
                counter[tok] += 1
        for word, freq in counter.most_common(self.max_size - len(self.SPECIAL)):
            if freq < min_freq:
                break
            if word not in self.word2idx:
                self.word2idx[word] = len(self.idx2word)
                self.idx2word.append(word)
        print(f"[Vocab] size = {len(self.idx2word)}")

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        text = text.lower()
        text = re.sub(r'[^\w\s]', ' ', text)
        return text.split()

    def encode(self, text: str, max_len: int = 512) -> List[int]:
        tokens = self._tokenize(text)[:max_len]
        return [self.word2idx.get(t, self.UNK) for t in tokens]

    def __len__(self):
        return len(self.idx2word)

    def save(self, path: str):
        with open(path, 'w') as f:
            json.dump({'word2idx': self.word2idx,
                       'idx2word': self.idx2word}, f)

    @classmethod
    def load(cls, path: str):
        v = cls()
        with open(path) as f:
            d = json.load(f)
        v.word2idx = d['word2idx']
        v.idx2word = d['idx2word']
        return v


# ────────────────────────────────────────────────────────────────────────────
# TF-IDF WEIGHTS
# ────────────────────────────────────────────────────────────────────────────
def compute_tfidf_weights(token_ids: List[int],
                          idf: Dict[int, float],
                          max_len: int) -> np.ndarray:
    """Return per-token TF-IDF weight array of length max_len."""
    weights = np.zeros(max_len, dtype=np.float32)
    if not token_ids:
        # Uniform weights over pad — will be renormalized in model anyway
        weights[:] = 1.0 / max_len
        return weights
    tf: Counter = Counter(token_ids)
    total = len(token_ids)
    default_idf = np.mean(list(idf.values())) if idf else 1.0
    for i, tid in enumerate(token_ids[:max_len]):
        tf_val  = tf[tid] / total
        idf_val = idf.get(tid, default_idf)
        weights[i] = tf_val * idf_val
    # Normalize; fall back to uniform if all zero
    s = weights.sum()
    if s > 0:
        weights /= s
    else:
        n = min(len(token_ids), max_len)
        weights[:n] = 1.0 / n
    return weights


def build_idf(all_token_ids: List[List[int]]) -> Dict[int, float]:
    N = len(all_token_ids)
    df: Counter = Counter()
    for ids in all_token_ids:
        for uid in set(ids):
            df[uid] += 1
    idf = {tid: log((N + 1) / (cnt + 1)) + 1 for tid, cnt in df.items()}
    return idf


# ────────────────────────────────────────────────────────────────────────────
# ENTITY EXTRACTION  (NER → triples)
# ────────────────────────────────────────────────────────────────────────────

# Simple relation categories
RELATION_MAP = {
    'PERSON':    0,
    'ORG':       1,
    'GPE':       2,
    'LOC':       3,
    'DATE':      4,
    'TIME':      5,
    'MONEY':     6,
    'PRODUCT':   7,
    'EVENT':     8,
    'NORP':      9,
    'MISC':     10,
    # Wikidata-style relations (subset, mapped to integers)
    'instance_of': 11,   # P31
    'subclass_of': 12,   # P279
    'part_of':     13,   # P361
    'country':     14,   # P17
    'located_in':  15,   # P131
    'capital_of':  16,   # P1376
    'owner':       17,   # P127
}
NUM_RELATIONS = len(RELATION_MAP) + 1   # +1 for UNK

ENTITY_VOCAB: Dict[str, int] = {'<PAD>': 0, '<UNK>': 1}

# Wikidata caching (in-memory; optionally persisted to disk)
WIKIDATA_SEARCH_URL = "https://www.wikidata.org/w/api.php"
WIKIDATA_SPARQL_URL = "https://query.wikidata.org/sparql"

WIKIDATA_CACHE = {
    'entity_to_qid': {},
    'qid_to_triples': {},
}


def get_entity_id(entity_text: str) -> int:
    entity_text = entity_text.lower().strip()
    if entity_text not in ENTITY_VOCAB:
        ENTITY_VOCAB[entity_text] = len(ENTITY_VOCAB)
    return ENTITY_VOCAB[entity_text]


def _wikidata_search_entity(entity_text: str, session: requests.Session,
                            timeout_s: float = 5.0) -> Optional[str]:
    """Search Wikidata for an entity label and return QID (best match)."""
    entity_text = entity_text.strip()
    if not entity_text:
        return None
    if entity_text in WIKIDATA_CACHE['entity_to_qid']:
        return WIKIDATA_CACHE['entity_to_qid'][entity_text]
    params = {
        'action': 'wbsearchentities',
        'search': entity_text,
        'language': 'en',
        'format': 'json',
        'limit': 1,
    }
    try:
        resp = session.get(WIKIDATA_SEARCH_URL, params=params, timeout=timeout_s)
        resp.raise_for_status()
        data = resp.json()
        qid = data.get('search', [{}])[0].get('id')
    except Exception:
        qid = None
    WIKIDATA_CACHE['entity_to_qid'][entity_text] = qid
    return qid


def _wikidata_fetch_triples(qid: str, session: requests.Session,
                            timeout_s: float = 10.0, limit: int = 15
                            ) -> List[Tuple[str, str]]:
    """Fetch limited (relation, tail_label) pairs for a QID via SPARQL."""
    if not qid:
        return []
    if qid in WIKIDATA_CACHE['qid_to_triples']:
        return WIKIDATA_CACHE['qid_to_triples'][qid]

    query = f"""
    SELECT ?prop ?propLabel ?objLabel WHERE {{
      VALUES ?prop {{ wdt:P31 wdt:P279 wdt:P361 wdt:P17 wdt:P131 wdt:P1376 wdt:P127 }}
      wd:{qid} ?prop ?obj .
      SERVICE wikibase:label {{ bd:serviceParam wikibase:language "en". }}
    }} LIMIT {limit}
    """
    params = {'format': 'json', 'query': query}
    triples: List[List[str]] = []
    try:
        resp = session.get(WIKIDATA_SPARQL_URL, params=params, timeout=timeout_s,
                           headers={'User-Agent': 'EKNet/1.0'})
        resp.raise_for_status()
        data = resp.json()
        for row in data.get('results', {}).get('bindings', []):
            prop_label = row.get('propLabel', {}).get('value')
            obj_label = row.get('objLabel', {}).get('value')
            if prop_label and obj_label:
                triples.append([prop_label, obj_label])
    except Exception:
        triples = []

    WIKIDATA_CACHE['qid_to_triples'][qid] = triples
    return triples


def _wikidata_relation_id(prop_label: str) -> int:
    prop_label = prop_label.strip().lower().replace(' ', '_')
    return RELATION_MAP.get(prop_label, NUM_RELATIONS - 1)


def extract_triples_spacy(text: str, max_triples: int = 30,
                          use_wikidata: bool = True,
                          session: Optional[requests.Session] = None
                          ) -> List[Tuple[int, int, int]]:
    """Use spaCy NER to extract triples. Optionally enrich with Wikidata."""
    doc = NLP(text[:5000])   # limit to 5000 chars for speed
    triples = []
    entities = [(ent.text, ent.label_) for ent in doc.ents]

    # Create local triples between consecutive entity pairs
    for i in range(len(entities) - 1):
        e1, l1 = entities[i]
        e2, _ = entities[i + 1]
        rel_id = RELATION_MAP.get(l1, NUM_RELATIONS - 1)
        h = get_entity_id(e1)
        t = get_entity_id(e2)
        triples.append((h, rel_id, t))
        if len(triples) >= max_triples:
            break

    if not use_wikidata or len(triples) >= max_triples:
        return triples[:max_triples]

    if session is None:
        session = requests.Session()

    # Enrich with Wikidata triples per entity
    for ent_text, _ in entities:
        if len(triples) >= max_triples:
            break
        qid = _wikidata_search_entity(ent_text, session=session)
        wd_triples = _wikidata_fetch_triples(qid, session=session)
        for prop_label, obj_label in wd_triples:
            rel_id = _wikidata_relation_id(prop_label)
            h = get_entity_id(ent_text)
            t = get_entity_id(obj_label)
            triples.append((h, rel_id, t))
            if len(triples) >= max_triples:
                break
        time.sleep(0.05)  # small delay to avoid hammering endpoint

    return triples[:max_triples]


def extract_triples_regex(text: str, max_triples: int = 30
                           ) -> List[Tuple[int, int, int]]:
    """Fallback: extract capitalized words as pseudo-entities."""
    words = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', text)
    words = list(dict.fromkeys(words))[:max_triples + 1]
    triples = []
    for i in range(len(words) - 1):
        h = get_entity_id(words[i])
        t = get_entity_id(words[i + 1])
        triples.append((h, 0, t))
        if len(triples) >= max_triples:
            break
    return triples


def extract_triples(text: str, max_triples: int = 30,
                    use_wikidata: bool = True,
                    session: Optional[requests.Session] = None,
                    use_spacy: bool = True):
    if SPACY_AVAILABLE and use_spacy:
        return extract_triples_spacy(text, max_triples,
                                     use_wikidata=use_wikidata,
                                     session=session)
    return extract_triples_regex(text, max_triples)


# ────────────────────────────────────────────────────────────────────────────
# SENTENCE SPLITTING + PSEUDO COMMENT
# ────────────────────────────────────────────────────────────────────────────
def split_sentences(text: str, max_sentences: int = 12) -> List[str]:
    # Simple English sentence splitter with punctuation heuristics
    sents = re.split(r'(?<=[.!?])\s+', text.strip())
    sents = [s.strip() for s in sents if s.strip()]
    return sents[:max_sentences]


def build_sentence_tokens(vocab: Vocabulary, text: str, idf: Dict[int, float],
                          max_sentences: int, max_words: int
                          ) -> Tuple[List[List[int]], List[List[float]]]:
    sents = split_sentences(text, max_sentences=max_sentences)
    sent_ids = []
    sent_weights = []
    for sent in sents:
        ids = vocab.encode(sent, max_len=max_words)
        weights = compute_tfidf_weights(ids, idf, max_words)
        sent_ids.append(ids + [0] * (max_words - len(ids)))
        sent_weights.append(weights.tolist())
    # Pad to fixed number of sentences
    while len(sent_ids) < max_sentences:
        sent_ids.append([0] * max_words)
        sent_weights.append([0.0] * max_words)
    return sent_ids[:max_sentences], sent_weights[:max_sentences]


def extract_pseudo_comment(text: str, vocab: Vocabulary, idf: Dict[int, float],
                           max_len: int = 50, top_k: int = 2) -> List[int]:
    """Extractive pseudo-comment using top TF-IDF sentences."""
    sents = split_sentences(text, max_sentences=12)
    if not sents:
        return [Vocabulary.BOS, Vocabulary.EOS]

    scores = []
    for sent in sents:
        ids = vocab.encode(sent, max_len=128)
        tfidf = compute_tfidf_weights(ids, idf, max_len=128)
        scores.append(float(np.sum(tfidf)))
    ranked = [s for _, s in sorted(zip(scores, sents), key=lambda x: -x[0])]
    comment_text = " ".join(ranked[:top_k])
    ids = vocab.encode(comment_text, max_len=max_len - 2)
    return [Vocabulary.BOS] + ids + [Vocabulary.EOS]


# ────────────────────────────────────────────────────────────────────────────
# ENTITY ONTOLOGY FEATURES  (heuristic, 18-dim)
# ────────────────────────────────────────────────────────────────────────────
ONTO_FEATURE_DIM = 18   # 4 dim categories with sub-fields = 18 total


def extract_ontology_features(text: str) -> np.ndarray:
    """
    Extract 18 binary/count features corresponding to the paper's
    4-dimension entity ontology (Place, Time, Object, Event).
    """
    feats = np.zeros(ONTO_FEATURE_DIM, dtype=np.float32)
    t = text.lower()

    # Place (7 features)
    feats[0] = 1 if re.search(r'\b(usa|uk|china|russia|india|france|germany)\b', t) else 0
    feats[1] = 1 if re.search(r'\b(asia|europe|africa|america|australia)\b', t) else 0
    feats[2] = 1 if re.search(r'\b(city|town|village|district|county)\b', t) else 0
    feats[3] = 1 if re.search(r'\b(somewhere|somewhere|area|region|zone)\b', t) else 0
    feats[4] = 1 if re.search(r'\b(he|she|they|it|his|her)\b', t) else 0
    feats[5] = 1 if re.search(r'\d{1,5}\s+\w+\s+(street|avenue|road|blvd)', t) else 0
    feats[6] = min(len(re.findall(r'\b[A-Z][a-z]+\b', text)), 20) / 20.0

    # Time (4 features)
    feats[7]  = 1 if re.search(r'\b(19|20)\d{2}\b', t) else 0
    feats[8]  = 1 if re.search(r'\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\b', t) else 0
    feats[9]  = 1 if re.search(r'\b\d{1,2}:\d{2}\b', t) else 0
    feats[10] = 1 if re.search(r'\b(recently|soon|later|eventually|eventually)\b', t) else 0

    # Object (3 features)
    feats[11] = min(len(re.findall(r'\b[A-Z][a-z]+\b', text)), 10) / 10.0
    feats[12] = 1 if re.search(r'\b(aka|also known as|called|dubbed)\b', t) else 0
    feats[13] = 1 if re.search(r'\b(it|this|that|those|these)\b', t) else 0

    # Event (4 features)
    feats[14] = 1 if re.search(r'\b(result|outcome|consequence|effect)\b', t) else 0
    feats[15] = 1 if re.search(r'\b(process|procedure|step|method)\b', t) else 0
    feats[16] = 1 if re.search(r'\b(cause|reason|because|due to|owing to)\b', t) else 0
    feats[17] = 1 if re.search(r'\b(event|incident|case|situation|crisis)\b', t) else 0

    return feats


# ────────────────────────────────────────────────────────────────────────────
# PYTORCH DATASET
# ────────────────────────────────────────────────────────────────────────────
class NewsDataset(Dataset):
    def __init__(self,
                 texts: List[str],
                 labels: List[int],
                 vocab: Vocabulary,
                 idf: Dict[int, float],
                 max_seq_len: int = 512,
                 max_triples: int = 30,
                 max_sentences: int = 12,
                 max_words_per_sentence: int = 40,
                 use_wikidata: bool = True,
                 use_spacy_ner: bool = True,
                 use_comment_gen: bool = False,
                 max_comment_len: int = 50,
                 wikidata_session: Optional[requests.Session] = None,
                 return_text: bool = False):
        self.texts       = texts
        self.labels      = labels
        self.vocab       = vocab
        self.idf         = idf
        self.max_seq_len = max_seq_len
        self.max_triples = max_triples
        self.max_sentences = max_sentences
        self.max_words_per_sentence = max_words_per_sentence
        self.use_wikidata = use_wikidata
        self.use_spacy_ner = use_spacy_ner
        self.use_comment_gen = use_comment_gen
        self.max_comment_len = max_comment_len
        self.wikidata_session = wikidata_session
        self.return_text = return_text

        # Pre-process
        print("[Dataset] Extracting features ...")
        self.token_ids_list  = [vocab.encode(t, max_seq_len) for t in texts]
        self.tfidf_list      = [compute_tfidf_weights(ids, idf, max_seq_len)
                                for ids in self.token_ids_list]
        self.triples_list    = [extract_triples(t, max_triples,
                               use_wikidata=use_wikidata,
                               session=wikidata_session,
                               use_spacy=use_spacy_ner)
                                for t in texts]
        self.onto_list       = [extract_ontology_features(t) for t in texts]
        self.sent_ids_list, self.sent_weights_list = zip(*[
            build_sentence_tokens(vocab, t, idf, max_sentences, max_words_per_sentence)
            for t in texts
        ])
        if self.use_comment_gen:
            self.comment_list = [extract_pseudo_comment(t, vocab, idf,
                                                       max_len=max_comment_len)
                                 for t in texts]
        print("[Dataset] Done.")

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        token_ids = self.token_ids_list[idx]
        L = self.max_seq_len
        padded_ids = token_ids + [0] * (L - len(token_ids))
        padded_ids = padded_ids[:L]

        tfidf = self.tfidf_list[idx]

        # Triples
        T = self.max_triples
        triples = self.triples_list[idx]
        head_ids = [tr[0] for tr in triples]
        rel_ids  = [tr[1] for tr in triples]
        tail_ids = [tr[2] for tr in triples]
        mask     = [1] * len(triples) + [0] * (T - len(triples))
        head_ids += [0] * (T - len(head_ids)); head_ids = head_ids[:T]
        rel_ids  += [0] * (T - len(rel_ids));  rel_ids  = rel_ids[:T]
        tail_ids += [0] * (T - len(tail_ids)); tail_ids = tail_ids[:T]
        mask      = mask[:T]

        item = {
            'token_ids':     torch.tensor(padded_ids, dtype=torch.long),
            'tfidf_weights': torch.tensor(tfidf,      dtype=torch.float),
            'head_ids':      torch.tensor(head_ids,   dtype=torch.long),
            'rel_ids':       torch.tensor(rel_ids,    dtype=torch.long),
            'tail_ids':      torch.tensor(tail_ids,   dtype=torch.long),
            'triple_mask':   torch.tensor(mask,       dtype=torch.float),
            'onto_features': torch.tensor(self.onto_list[idx], dtype=torch.float),
            'labels':        torch.tensor(self.labels[idx],    dtype=torch.long),
            'sentence_ids':  torch.tensor(self.sent_ids_list[idx], dtype=torch.long),
            'sentence_weights': torch.tensor(self.sent_weights_list[idx], dtype=torch.float),
        }
        if self.use_comment_gen:
            comment = self.comment_list[idx]
            padded = comment + [Vocabulary.PAD] * (self.max_comment_len - len(comment))
            item['comment_ids'] = torch.tensor(padded[:self.max_comment_len], dtype=torch.long)
        if self.return_text:
            item['raw_text'] = self.texts[idx]
        return item


# ────────────────────────────────────────────────────────────────────────────
# DATA LOADING HELPERS
# ────────────────────────────────────────────────────────────────────────────
def load_real_or_fake(filepath: str) -> Tuple[List[str], List[int]]:
    """
    Kaggle 'Real or Fake' dataset.
    Columns: id, title, text, label  (1=FAKE, 0=REAL  or string FAKE/REAL)
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"\n[Error] File not found: '{filepath}'\n"
            f"  Download the dataset from:\n"
            f"  https://www.kaggle.com/rchitic17/real-or-fake\n"
            f"  Then run:  python run_eknet.py --dataset real_or_fake "
            f"--filepath path/to/your_file.csv\n"
            f"  Or run without --filepath to use built-in sample data."
        )
    df = pd.read_csv(filepath)
    print(f"[Data] Columns found: {list(df.columns)}")

    # Auto-detect text column
    text_col = None
    for candidate in ['text', 'Text', 'body', 'Body', 'content', 'article']:
        if candidate in df.columns:
            text_col = candidate
            break
    if text_col is None:
        raise ValueError(
            f"[Error] Could not find a text column. "
            f"Columns: {list(df.columns)}. Expected: text, body, content."
        )

    # Auto-detect label column
    label_col = None
    for candidate in ['label', 'Label', 'fake', 'Fake', 'target', 'class']:
        if candidate in df.columns:
            label_col = candidate
            break
    if label_col is None:
        raise ValueError(
            f"[Error] Could not find a label column. "
            f"Columns: {list(df.columns)}. Expected: label, fake, target."
        )

    df = df.dropna(subset=[text_col])
    texts = df[text_col].astype(str).tolist()
    raw_labels = df[label_col].tolist()

    labels = []
    for lb in raw_labels:
        if isinstance(lb, str):
            labels.append(1 if lb.strip().upper() in ('FAKE', '1', 'TRUE', 'YES') else 0)
        else:
            labels.append(int(lb))
    print(f"[Data] Loaded {len(texts)} rows | text_col='{text_col}' label_col='{label_col}'")
    return texts, labels


def load_fake_news_detection(filepath: str) -> Tuple[List[str], List[int]]:
    """
    Kaggle 'Fake News Detection' dataset.
    Columns: URLs, Headline, Body, Label  (1=fake, 0=real)
    Also handles variants with different column names.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"\n[Error] File not found: '{filepath}'\n"
            f"  Download the dataset from:\n"
            f"  https://www.kaggle.com/jruvika/fake-news-detection\n"
            f"  Then run:  python run_eknet.py --dataset fake_news_detection "
            f"--filepath path/to/your_file.csv\n"
            f"  Or run without --filepath to use built-in sample data."
        )
    df = pd.read_csv(filepath)
    print(f"[Data] Columns found: {list(df.columns)}")

    # Auto-detect text column
    text_col = None
    for candidate in ['Body', 'body', 'text', 'Text', 'content', 'Content', 'article']:
        if candidate in df.columns:
            text_col = candidate
            break
    if text_col is None:
        raise ValueError(
            f"[Error] Could not find a text column. "
            f"Columns are: {list(df.columns)}. "
            f"Expected one of: Body, text, content, article."
        )

    # Auto-detect label column
    label_col = None
    for candidate in ['Label', 'label', 'fake', 'Fake', 'target', 'class']:
        if candidate in df.columns:
            label_col = candidate
            break
    if label_col is None:
        raise ValueError(
            f"[Error] Could not find a label column. "
            f"Columns are: {list(df.columns)}. "
            f"Expected one of: Label, label, fake, target."
        )

    df = df.dropna(subset=[text_col])
    texts = df[text_col].astype(str).tolist()
    raw_labels = df[label_col].tolist()

    labels = []
    for lb in raw_labels:
        if isinstance(lb, str):
            labels.append(1 if lb.strip().upper() in ('FAKE', '1', 'TRUE', 'YES') else 0)
        else:
            labels.append(int(lb))
    print(f"[Data] Loaded {len(texts)} rows | text_col='{text_col}' label_col='{label_col}'")
    return texts, labels


def load_sample_data(n_samples: int = 500) -> Tuple[List[str], List[int]]:
    """
    Generate synthetic data for testing / demo when real CSVs are absent.
    """
    np.random.seed(42)
    fake_phrases = [
        "BREAKING: Secret plot by government to control weather revealed.",
        "Scientists confirm moon is made of cheese, NASA cover-up exposed.",
        "Leaked documents show celebrity faked their own death.",
        "Miracle cure for cancer suppressed by big pharma.",
        "Aliens living among us, whistleblower claims.",
    ]
    real_phrases = [
        "The Federal Reserve raised interest rates by 25 basis points on Wednesday.",
        "Scientists at MIT have developed a new battery technology.",
        "The United Nations called for a ceasefire in the region.",
        "Apple reported record quarterly earnings beating analyst expectations.",
        "Health officials warned about rising cases of flu this winter.",
    ]
    texts, labels = [], []
    for _ in range(n_samples):
        if np.random.random() < 0.5:
            base = np.random.choice(fake_phrases)
            extra = " ".join(np.random.choice(fake_phrases, 3))
            texts.append(base + " " + extra)
            labels.append(1)
        else:
            base = np.random.choice(real_phrases)
            extra = " ".join(np.random.choice(real_phrases, 3))
            texts.append(base + " " + extra)
            labels.append(0)
    return texts, labels


def prepare_dataloaders(
        data_source: str = "sample",
        filepath: Optional[str] = None,
        batch_size: int = 32,
        max_seq_len: int = 256,
        max_triples: int = 20,
    max_sentences: int = 12,
    max_words_per_sentence: int = 40,
        val_ratio: float = 0.15,
        test_ratio: float = 0.15,
    vocab_save_path: Optional[str] = None,
    use_wikidata: bool = True,
    use_spacy_ner: bool = True,
    use_comment_gen: bool = False,
    max_comment_len: int = 50,
    wikidata_cache_path: Optional[str] = None,
    return_text_for_test: bool = False
) -> Tuple[DataLoader, DataLoader, DataLoader, Vocabulary, dict]:
    """
    Returns: train_loader, val_loader, test_loader, vocab, config_extras
    """
    # ── Load raw data ────────────────────────────────────────────────────
    if data_source == "real_or_fake" and filepath:
        texts, labels = load_real_or_fake(filepath)
    elif data_source == "fake_news_detection" and filepath:
        texts, labels = load_fake_news_detection(filepath)
    else:
        print("[Data] Using synthetic sample data for demo.")
        texts, labels = load_sample_data(500)

    print(f"[Data] Total samples: {len(texts)}  |  "
          f"Fake: {sum(labels)}  Real: {len(labels)-sum(labels)}")

    # ── Split ────────────────────────────────────────────────────────────
    idx = list(range(len(texts)))
    train_idx, tmp_idx = train_test_split(idx, test_size=val_ratio + test_ratio,
                                          random_state=42, stratify=labels)
    val_size = val_ratio / (val_ratio + test_ratio)
    tmp_labels = [labels[i] for i in tmp_idx]
    val_idx, test_idx = train_test_split(tmp_idx, test_size=1 - val_size,
                                         random_state=42, stratify=tmp_labels)

    train_texts  = [texts[i]  for i in train_idx]
    train_labels = [labels[i] for i in train_idx]
    val_texts    = [texts[i]  for i in val_idx]
    val_labels   = [labels[i] for i in val_idx]
    test_texts   = [texts[i]  for i in test_idx]
    test_labels  = [labels[i] for i in test_idx]

    # ── Vocabulary ───────────────────────────────────────────────────────
    vocab = Vocabulary(max_size=30000)
    vocab.build(train_texts, min_freq=2)
    if vocab_save_path:
        vocab.save(vocab_save_path)
        print(f"[Vocab] Saved to {vocab_save_path}")

    # ── IDF ──────────────────────────────────────────────────────────────
    all_train_ids = [vocab.encode(t, max_seq_len) for t in train_texts]
    idf = build_idf(all_train_ids)

    # ── Datasets ─────────────────────────────────────────────────────────
    # Load Wikidata cache if provided
    if wikidata_cache_path and os.path.exists(wikidata_cache_path):
        try:
            with open(wikidata_cache_path) as f:
                cache_data = json.load(f)
            WIKIDATA_CACHE['entity_to_qid'] = cache_data.get('entity_to_qid', {})
            WIKIDATA_CACHE['qid_to_triples'] = cache_data.get('qid_to_triples', {})
            print(f"[Wikidata] Cache loaded from {wikidata_cache_path}")
        except Exception:
            print("[Wikidata] Failed to load cache; continuing without it.")

    session = requests.Session()
    train_ds = NewsDataset(train_texts, train_labels, vocab, idf,
                           max_seq_len, max_triples, max_sentences,
                           max_words_per_sentence, use_wikidata, use_spacy_ner,
                           use_comment_gen, max_comment_len,
                           wikidata_session=session,
                           return_text=False)
    val_ds   = NewsDataset(val_texts,   val_labels,   vocab, idf,
                           max_seq_len, max_triples, max_sentences,
                           max_words_per_sentence, use_wikidata, use_spacy_ner,
                           use_comment_gen, max_comment_len,
                           wikidata_session=session,
                           return_text=False)
    test_ds  = NewsDataset(test_texts,  test_labels,  vocab, idf,
                           max_seq_len, max_triples, max_sentences,
                           max_words_per_sentence, use_wikidata, use_spacy_ner,
                           use_comment_gen, max_comment_len,
                           wikidata_session=session,
                           return_text=return_text_for_test)

    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True,  num_workers=0, drop_last=False)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size,
                              shuffle=False, num_workers=0)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size,
                              shuffle=False, num_workers=0)

    # Persist Wikidata cache
    if wikidata_cache_path:
        try:
            with open(wikidata_cache_path, 'w') as f:
                json.dump(WIKIDATA_CACHE, f)
            print(f"[Wikidata] Cache saved to {wikidata_cache_path}")
        except Exception:
            print("[Wikidata] Failed to save cache.")

    config_extras = {
        'vocab_size':   len(vocab),
        'num_entities': max(ENTITY_VOCAB.values()) + 10,
        'onto_dim':     ONTO_FEATURE_DIM,
    }
    return train_loader, val_loader, test_loader, vocab, config_extras