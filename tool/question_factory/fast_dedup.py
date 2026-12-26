"""Koneksia Hizli & $0 Maliyetli Cok Katmanli Tekillik (Deduplication) Motoru.

Eski `quality_filter.py` icindeki O(N*M) `difflib.SequenceMatcher` dongusu yerine:
  1. Katman 1 — Normalizasyon + SHA-256 tam eslesme (O(1))
  2. Katman 2 — Durma-kelimesi temizlenmis Ters Indeks (Inverted Index) + IDF agirlikli
     aday secimi + TF-IDF Kosinus benzerligi (sadece adaylar uzerinde)
  3. Katman 3 — C++ hizlandirmali `rapidfuzz` (token_set_ratio / WRatio) ile sadece
     en yakin ilk K adayda ince kontrol (difflib'e gore 50-100x hizli)
  4. Katman 4 — Kalip/acilis (4-gram stem) frekans raporu

Ek olarak istege bagli `--benchmark` bayragi ile eski SequenceMatcher ile hiz
karsilastirmasi yapar. Hicbir harici API cagrisi yapmaz ($0 maliyet).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from rapidfuzz import fuzz as _rf_fuzz
except ImportError:  # pragma: no cover
    _rf_fuzz = None

from difflib import SequenceMatcher


# --- Dil Normalizasyon & Stopword Setleri ---

_NON_ALNUM = re.compile(r"[^a-z0-9çğıöşü\s]+", re.IGNORECASE)
_MULTI_SPACE = re.compile(r"\s+")

_TR_FOLD = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosucgiosu")

# Endonezyaca ve Turkce'de her soruda SIK gecen, ayirt ediciligi dusuk kelimeler.
# Tam eslesme (SHA-256) asla bunlari silmez; sadece Inverted Index & TF-IDF aday
# secerken gereksiz yuzlerce alakasiz eslesmeyi keser.
ID_STOPWORDS: frozenset[str] = frozenset(
    {
        "apa", "siapa", "kapan", "dimana", "kenapa", "mengapa", "bagaimana", "gimana",
        "yang", "yg", "dan", "atau", "tapi", "kalau", "kalo", "jika", "bila", "sama",
        "buat", "untuk", "dari", "dengan", "di", "ke", "pada", "dalam", "ini", "itu",
        "kamu", "aku", "gue", "gw", "lo", "lu", "kita", "kami", "kalian", "mereka",
        "dia", "nya", "ya", "sih", "nih", "dong", "deh", "kok", "lah", "kan", "yuk",
        "aja", "saja", "banget", "bgt", "paling", "lebih", "kurang", "sangat", "cukup",
        "nggak", "enggak", "gak", "ga", "tidak", "tak", "bukan", "udah", "sudah",
        "belum", "lagi", "masih", "pernah", "akan", "bisa", "mau", "ingin", "pengen",
        "harus", "boleh", "ada", "jadi", "kalau", "pas", "saat", "waktu", "hal",
        "satu", "dua", "menurut", "menurutmu", "jujur", "coba", "ceritain", "pilih",
        "kira", "sebenernya", "sebenarnya", "biasanya", "sering", "perasaan", "tentang",
        "seperti", "kayak", "kalo", "deh", "sih", "tuh", "nih", "loh", "eh", "oh",
        "hal", "halnya", "punya", "bikin", "buat", "biar", "supaya", "karena", "karna",
        "sebuah", "orang", "seorang", "mana", "berapa", "gitu", "gini", "banget",
    }
)

TR_STOPWORDS: frozenset[str] = frozenset(
    {
        "bir", "ve", "ile", "veya", "ya", "da", "de", "ki", "bu", "su", "o", "ne",
        "nasil", "neden", "niye", "kim", "kimin", "kime", "hangi", "hangisi", "nerede",
        "nereye", "kac", "mi", "mu", "misin", "musun", "mısın", "musun", "mı", "mü",
        "sen", "senin", "sana", "seni", "sende", "ben", "benim", "bana", "beni", "bende",
        "biz", "bizim", "bize", "bizi", "siz", "sizin", "onun", "onlar", "kendi", "kendin",
        "en", "cok", "daha", "az", "kadar", "gibi", "icin", "gore", "sonra", "once",
        "simdi", "her", "hic", "bazi", "butun", "tum", "ama", "fakat", "ancak", "sadece",
        "eger", "sence", "bence", "gercekten", "durustce", "olarak", "olsa", "olur",
        "oldu", "olsun", "olan", "oldugu", "oldugun", "var", "yok", "degil", "sey",
        "seyi", "seyler", "an", "ani", "zaman", "gun", "hayatinda", "kisi", "insan",
        "hakkinda", "bunu", "buna", "bunun", "onu", "ona", "şeyi", "çok", "için",
        "değil", "hiç", "nasıl", "daha", "göre", "önce", "şimdi", "bütün", "tüm",
        "düşün", "anlat", "söyle", "paylaş", "seç", "hangisini", "hangisidir", "nedir",
    }
)

ALL_STOPWORDS: frozenset[str] = ID_STOPWORDS | TR_STOPWORDS


def normalize_text(text: str, *, fold_tr: bool = False) -> str:
    s = text.lower().strip()
    if fold_tr:
        s = s.translate(_TR_FOLD)
    s = _NON_ALNUM.sub(" ", s)
    return _MULTI_SPACE.sub(" ", s).strip()


def sha256_hash(norm: str) -> str:
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def extract_content_tokens(norm: str, lang: str) -> list[str]:
    stops = ID_STOPWORDS if lang == "id" else TR_STOPWORDS
    toks = [t for t in norm.split() if len(t) >= 3 and t not in stops]
    # Cok kisa / tamamen stopword cumlelerde bos kalmasin diye 2+ harflileri koru.
    if not toks:
        toks = [t for t in norm.split() if len(t) >= 2]
    return toks


def extract_char_ngrams(norm: str, n: int = 4) -> set[str]:
    compact = norm.replace(" ", "_")
    if len(compact) < n:
        return {compact} if compact else set()
    return {compact[i : i + n] for i in range(len(compact) - n + 1)}


def _fuzz_ratio(a: str, b: str) -> float:
    if _rf_fuzz is not None:
        return _rf_fuzz.ratio(a, b) / 100.0
    return SequenceMatcher(None, a, b).ratio()


def _fuzz_token_set(a: str, b: str) -> float:
    if _rf_fuzz is not None:
        return _rf_fuzz.token_set_ratio(a, b) / 100.0
    wa, wb = set(a.split()), set(b.split())
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)


def _fuzz_token_sort(a: str, b: str) -> float:
    if _rf_fuzz is not None:
        return _rf_fuzz.token_sort_ratio(a, b) / 100.0
    return SequenceMatcher(None, " ".join(sorted(a.split())), " ".join(sorted(b.split()))).ratio()


@dataclass(frozen=True)
class DuplicateMatch:
    lang: str
    reason: str
    score: float
    matched_id: str
    matched_text: str


class _SingleLangIndex:
    """Tek dil (id veya tr) icin artimli (incremental) hizli benzerlik indeksi."""

    def __init__(
        self,
        lang: str,
        *,
        cosine_threshold: float = 0.72,
        fuzzy_threshold: float = 0.76,
        token_sort_threshold: float = 0.78,
        char_jaccard_threshold: float = 0.62,
        max_candidates: int = 30,
    ) -> None:
        self.lang = lang
        self.cosine_threshold = cosine_threshold
        self.fuzzy_threshold = fuzzy_threshold
        self.token_sort_threshold = token_sort_threshold
        self.char_jaccard_threshold = char_jaccard_threshold
        self.max_candidates = max_candidates

        self._hashes: dict[str, int] = {}
        self._ids: list[str] = []
        self._norms: list[str] = []
        self._raw_texts: list[str] = []
        self._token_counts: list[Counter[str]] = []
        self._doc_freq: Counter[str] = Counter()
        self._inverted: dict[str, list[int]] = defaultdict(list)
        # Yuksek frekansli kelimeleri (dokumanlarin %20'sinden fazlasi) aday uretiminde atla.
        self._prefix_counts: Counter[str] = Counter()

    def __len__(self) -> int:
        return len(self._ids)

    def _idf(self, term: str) -> float:
        n = len(self._ids) + 1
        df = self._doc_freq.get(term, 0)
        return math.log((n + 1.0) / (df + 1.0)) + 1.0

    def _cosine_idf(self, c_a: Counter[str], c_b: Counter[str]) -> float:
        dot = 0.0
        na = 0.0
        nb = 0.0
        for t, va in c_a.items():
            w = self._idf(t)
            wa = va * w
            na += wa * wa
            vb = c_b.get(t)
            if vb:
                dot += wa * (vb * w)
        for t, vb in c_b.items():
            w = self._idf(t)
            wb = vb * w
            nb += wb * wb
        if na == 0.0 or nb == 0.0:
            return 0.0
        return dot / math.sqrt(na * nb)

    def _get_candidates(self, tokens: list[str]) -> list[int]:
        if not tokens or not self._ids:
            return []
        max_df = max(25, int(len(self._ids) * 0.18))
        # Aday skorlama: nadir ortak kelimelere daha yuksek agirlik ver.
        scores: dict[int, float] = defaultdict(float)
        for tok in set(tokens):
            df = self._doc_freq.get(tok, 0)
            if df == 0 or df > max_df:
                continue
            weight = self._idf(tok)
            for doc_idx in self._inverted[tok]:
                scores[doc_idx] += weight
        if not scores:
            return []
        if len(scores) <= self.max_candidates:
            return list(scores.keys())
        return [
            idx
            for idx, _ in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[
                : self.max_candidates
            ]
        ]

    def check(self, text: str) -> DuplicateMatch | None:
        norm = normalize_text(text, fold_tr=(self.lang == "tr"))
        if not norm:
            return None

        # Katman 1: SHA-256 tam eslesme (O(1)).
        h = sha256_hash(norm)
        if h in self._hashes:
            idx = self._hashes[h]
            return DuplicateMatch(
                lang=self.lang,
                reason="exact_sha256",
                score=1.0,
                matched_id=self._ids[idx],
                matched_text=self._raw_texts[idx],
            )

        # Katman 2: Ters indeks ile en yakin K adayi bul.
        tokens = extract_content_tokens(norm, self.lang)
        candidates = self._get_candidates(tokens)
        if not candidates:
            return None

        c_q = Counter(tokens)
        q_ngrams = extract_char_ngrams(norm, 4)
        q_words = set(tokens)

        best_match: DuplicateMatch | None = None
        for idx in candidates:
            cand_norm = self._norms[idx]

            # 2a: IDF agirlikli TF-IDF Kosinus benzerligi
            cos = self._cosine_idf(c_q, self._token_counts[idx])
            if cos >= self.cosine_threshold:
                m = DuplicateMatch(
                    lang=self.lang,
                    reason="tfidf_cosine",
                    score=round(cos, 4),
                    matched_id=self._ids[idx],
                    matched_text=self._raw_texts[idx],
                )
                if best_match is None or m.score > best_match.score:
                    best_match = m
                continue

            # 3a: Hizli rapidfuzz ratio & token_sort_ratio
            fr = _fuzz_ratio(norm, cand_norm)
            if fr >= self.fuzzy_threshold:
                m = DuplicateMatch(
                    lang=self.lang,
                    reason="rapidfuzz_ratio",
                    score=round(fr, 4),
                    matched_id=self._ids[idx],
                    matched_text=self._raw_texts[idx],
                )
                if best_match is None or m.score > best_match.score:
                    best_match = m
                continue

            ts = _fuzz_token_sort(norm, cand_norm)
            if ts >= self.token_sort_threshold:
                m = DuplicateMatch(
                    lang=self.lang,
                    reason="rapidfuzz_token_sort",
                    score=round(ts, 4),
                    matched_id=self._ids[idx],
                    matched_text=self._raw_texts[idx],
                )
                if best_match is None or m.score > best_match.score:
                    best_match = m
                continue

            # 3b: Karakter 4-gram Jaccard (yalnizca en az 2 ortak anlamli kelime varsa)
            cand_words = set(self._token_counts[idx].keys())
            if len(q_words & cand_words) >= 2 and (len(q_words & cand_words) / max(1, min(len(q_words), len(cand_words)))) >= 0.65:
                c_ngrams = extract_char_ngrams(cand_norm, 4)
                jacc = len(q_ngrams & c_ngrams) / max(1, len(q_ngrams | c_ngrams))
                if jacc >= self.char_jaccard_threshold:
                    m = DuplicateMatch(
                        lang=self.lang,
                        reason="char4_jaccard",
                        score=round(jacc, 4),
                        matched_id=self._ids[idx],
                        matched_text=self._raw_texts[idx],
                    )
                    if best_match is None or m.score > best_match.score:
                        best_match = m

        return best_match

    def add(self, card_id: str, text: str) -> None:
        norm = normalize_text(text, fold_tr=(self.lang == "tr"))
        if not norm:
            return
        h = sha256_hash(norm)
        if h in self._hashes:
            return
        idx = len(self._ids)
        tokens = extract_content_tokens(norm, self.lang)
        tc = Counter(tokens)

        self._hashes[h] = idx
        self._ids.append(card_id)
        self._norms.append(norm)
        self._raw_texts.append(text)
        self._token_counts.append(tc)

        for tok in tc:
            self._doc_freq[tok] += 1
            self._inverted[tok].append(idx)

        words = norm.split()
        if len(words) >= 4:
            self._prefix_counts[" ".join(words[:4])] += 1

    def top_prefixes(self, limit: int = 10) -> list[tuple[str, int]]:
        return self._prefix_counts.most_common(limit)


class FastQuestionDeduplicator:
    """Hem Endonezyaca (ID) hem Turkce (TR) icin cok katmanli hizli tekillik denetleyicisi."""

    def __init__(
        self,
        *,
        cosine_threshold: float = 0.72,
        fuzzy_threshold: float = 0.76,
        token_sort_threshold: float = 0.78,
        char_jaccard_threshold: float = 0.62,
        max_candidates: int = 30,
    ) -> None:
        self.id_index = _SingleLangIndex(
            "id",
            cosine_threshold=cosine_threshold,
            fuzzy_threshold=fuzzy_threshold,
            token_sort_threshold=token_sort_threshold,
            char_jaccard_threshold=char_jaccard_threshold,
            max_candidates=max_candidates,
        )
        self.tr_index = _SingleLangIndex(
            "tr",
            cosine_threshold=cosine_threshold,
            fuzzy_threshold=fuzzy_threshold,
            token_sort_threshold=token_sort_threshold,
            char_jaccard_threshold=char_jaccard_threshold,
            max_candidates=max_candidates,
        )
        self._seen_ids: set[str] = set()

    def register(self, card: dict[str, Any]) -> None:
        cid = str(card.get("id", "")).strip()
        if cid:
            self._seen_ids.add(cid)
        tid = str(card.get("template_text", "")).strip()
        ttr = str(card.get("template_text_tr", "")).strip()
        if tid:
            self.id_index.add(cid, tid)
        if ttr:
            self.tr_index.add(cid, ttr)

    def register_all(self, cards: list[dict[str, Any]]) -> None:
        for c in cards:
            self.register(c)

    def check(self, card: dict[str, Any]) -> DuplicateMatch | None:
        cid = str(card.get("id", "")).strip()
        tid = str(card.get("template_text", "")).strip()
        ttr = str(card.get("template_text_tr", "")).strip()

        if tid:
            m = self.id_index.check(tid)
            if m is not None:
                return m
        if ttr:
            m = self.tr_index.check(ttr)
            if m is not None:
                return m
        return None

    def check_and_add(self, card: dict[str, Any]) -> DuplicateMatch | None:
        m = self.check(card)
        if m is not None:
            return m
        self.register(card)
        return None


def _run_benchmark(baseline_path: Path, sample_count: int = 200) -> dict[str, Any]:
    cards = json.loads(baseline_path.read_text(encoding="utf-8"))
    if isinstance(cards, dict):
        cards = cards.get("cards", [])

    # 1. Yeni fast_dedup motoru: tum havuzu indeksle + sample_count sorguyu kontrol et.
    t0 = time.perf_counter()
    dedup = FastQuestionDeduplicator()
    dedup.register_all(cards)
    t_index = time.perf_counter() - t0

    probe = [
        {
            "id": f"probe_{i}",
            "template_text": c["template_text"] + " banget nih" if i % 2 == 0 else "Kalau besok hujan deras di Jakarta, kamu lebih milih tidur atau ngopi santai nomor " + str(i) + "?",
            "template_text_tr": c["template_text_tr"] + " gerçekten" if i % 2 == 0 else "Yarın sağanak yağmur yağsa evde uyumayı mı yoksa sakin bir kahve içmeyi mi seçersin " + str(i) + "?",
        }
        for i, c in enumerate(cards[:sample_count])
    ]

    t1 = time.perf_counter()
    fast_hits = sum(1 for p in probe if dedup.check(p) is not None)
    t_fast = time.perf_counter() - t1

    # 2. Eski SequenceMatcher yaklasimi: sadece 20 sorgu olcup sample_count'a ve 5000'e oranla.
    old_norms = [normalize_text(c.get("template_text", "")) for c in cards]
    old_norms += [normalize_text(c.get("template_text_tr", "")) for c in cards]
    mini_n = min(15, len(probe))
    t2 = time.perf_counter()
    for p in probe[:mini_n]:
        p_id = normalize_text(p["template_text"])
        p_id_w = set(p_id.split())
        for ex in old_norms:
            if not ex:
                continue
            ex_w = set(ex.split())
            j = len(p_id_w & ex_w) / max(1, len(p_id_w | ex_w))
            if 0.25 <= j < 0.72:
                SequenceMatcher(None, p_id, ex).ratio()
    t_old_mini = time.perf_counter() - t2
    t_old_est_sample = (t_old_mini / max(1, mini_n)) * sample_count
    t_old_est_5000 = (t_old_mini / max(1, mini_n)) * 5000

    fast_est_5000 = t_index + (t_fast / max(1, sample_count)) * 5000
    speedup = t_old_est_5000 / max(1e-6, fast_est_5000)

    return {
        "baseline_cards": len(cards),
        "rapidfuzz_enabled": _rf_fuzz is not None,
        "index_build_seconds": round(t_index, 4),
        "probe_count": sample_count,
        "probe_duplicates_caught": fast_hits,
        "fast_probe_seconds": round(t_fast, 4),
        "fast_est_5000_seconds": round(fast_est_5000, 3),
        "old_sequencematcher_mini_15_seconds": round(t_old_mini, 4),
        "old_est_5000_seconds": round(t_old_est_5000, 2),
        "estimated_speedup_x": round(speedup, 1),
        "api_cost_usd": 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Koneksia Fast $0 Deduplication Engine")
    parser.add_argument("--baseline", type=Path, required=True, help="Mevcut kartlar JSON dosyasi")
    parser.add_argument("--candidates", type=Path, help="Kontrol edilecek yeni kartlar JSON dosyasi")
    parser.add_argument("--report", type=Path, help="Rapor JSON cikti yolu")
    parser.add_argument("--benchmark", action="store_true", help="Eski SequenceMatcher ile hiz testi")
    args = parser.parse_args()

    if args.benchmark:
        res = _run_benchmark(args.baseline)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if not args.candidates:
        parser.error("--candidates veya --benchmark gerekli")

    t0 = time.perf_counter()
    base_data = json.loads(args.baseline.read_text(encoding="utf-8"))
    base_cards = base_data.get("cards", []) if isinstance(base_data, dict) else base_data

    cand_data = json.loads(args.candidates.read_text(encoding="utf-8"))
    cand_cards = cand_data.get("cards", []) if isinstance(cand_data, dict) else cand_data

    dedup = FastQuestionDeduplicator()
    dedup.register_all(base_cards)

    unique_cards: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    reason_counts: Counter[str] = Counter()

    for c in cand_cards:
        m = dedup.check_and_add(c)
        if m is None:
            unique_cards.append(c)
        else:
            reason_counts[f"{m.lang}:{m.reason}"] += 1
            rejected.append(
                {
                    "id": c.get("id"),
                    "mode": c.get("mode"),
                    "difficulty": c.get("difficulty"),
                    "template_text": c.get("template_text"),
                    "template_text_tr": c.get("template_text_tr"),
                    "matched_id": m.matched_id,
                    "matched_text": m.matched_text,
                    "lang": m.lang,
                    "reason": m.reason,
                    "score": m.score,
                }
            )

    elapsed = time.perf_counter() - t0
    report = {
        "baseline_count": len(base_cards),
        "candidates_count": len(cand_cards),
        "unique_accepted": len(unique_cards),
        "duplicates_rejected": len(rejected),
        "reason_breakdown": dict(reason_counts),
        "elapsed_seconds": round(elapsed, 4),
        "api_cost_usd": 0.0,
        "rapidfuzz_enabled": _rf_fuzz is not None,
        "top_id_prefixes": dedup.id_index.top_prefixes(10),
        "top_tr_prefixes": dedup.tr_index.top_prefixes(10),
        "rejected_samples": rejected[:40],
    }
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps({k: v for k, v in report.items() if k != "rejected_samples"}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
