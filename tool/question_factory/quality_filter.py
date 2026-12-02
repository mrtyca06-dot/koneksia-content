"""Koneksia kart sema dogrulamasi, NSFW/kufur filtresi ve tekrar (duplicate) kalkani."""

from __future__ import annotations

import hashlib
import re
from difflib import SequenceMatcher
from typing import Any

from config import DIFFICULTIES, MODES

# URL/link veya uygunsuz icerik engelleme (TR + ID + EN temel filtre).
_URL_PATTERN = re.compile(r"(https?://|www\.|\.[a-z]{2,4}/|@\w+)", re.IGNORECASE)
_BANNED_WORDS: frozenset[str] = frozenset(
    {
        "porn",
        "porno",
        "bokep",
        "kontol",
        "memek",
        "ngentot",
        "anjing",
        "bangsat",
        "pepek",
        "colmek",
        "siktir",
        "orospu",
        "amk",
        "aq",
        "yarrak",
        "ibne",
        "pezevenk",
        "fuck",
        "bitch",
        "suicide",
        "bunuh diri",
        "intihar",
    }
)
_WORD_BOUNDARY_CACHE = [
    re.compile(rf"(?<!\w){re.escape(word)}(?!\w)", re.IGNORECASE)
    for word in _BANNED_WORDS
]
_POLITICAL_BANNED_WORDS: frozenset[str] = frozenset(
    {
        # Endonezya & genel siyaset / hassas politik konular
        "politik",
        "partai",
        "pemilu",
        "pilpres",
        "pilkada",
        "caleg",
        "presiden",
        "wapres",
        "menteri",
        "dpr",
        "mpr",
        "kpk",
        "korupsi",
        "rezim",
        "demo",
        "unjuk rasa",
        "pki",
        "komunis",
        "radikal",
        "teroris",
        "penistaan",
        "kafir",
        "sara",
        # Turkiye & uluslararasi siyaset / catisma
        "siyaset",
        "siyasi",
        "seçim",
        "secim",
        "hükümet",
        "hukumet",
        "muhalefet",
        "cumhurbaşkanı",
        "cumhurbaskani",
        "başbakan",
        "basbakan",
        "milletvekili",
        "meclis",
        "darbe",
        "terör",
        "teror",
        "israil",
        "israel",
        "filistin",
        "palestina",
        "gaza",
        "savaş",
        "savas",
        "perang",
    }
)
_POLITICAL_BOUNDARY_CACHE = [
    re.compile(rf"(?<!\w){re.escape(word)}(?!\w)", re.IGNORECASE)
    for word in _POLITICAL_BANNED_WORDS
]
_NON_ALNUM = re.compile(r"[^a-z0-9çğıöşü\s]+", re.IGNORECASE)
_MULTI_SPACE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    cleaned = _NON_ALNUM.sub(" ", text.lower().strip())
    return _MULTI_SPACE.sub(" ", cleaned).strip()


def text_fingerprint(text: str) -> str:
    return hashlib.sha256(normalize_text(text).encode("utf-8")).hexdigest()


def contains_banned_content(text: str) -> bool:
    if _URL_PATTERN.search(text):
        return True
    return any(pattern.search(text) for pattern in _WORD_BOUNDARY_CACHE)


def contains_political_content(text: str) -> bool:
    return any(pattern.search(text) for pattern in _POLITICAL_BOUNDARY_CACHE)


def check_suggestion_safety(text: str) -> tuple[bool, str]:
    """Kullanici soru onerisi icin kufur/NSFW/URL + politik/siyasi konu kontrolu."""
    if _URL_PATTERN.search(text):
        return False, "url_or_handle"
    if any(pattern.search(text) for pattern in _WORD_BOUNDARY_CACHE):
        return False, "profanity_or_nsfw"
    if contains_political_content(text):
        return False, "political_or_sensitive"
    return True, "ok"


def similarity_score(a_norm: str, b_norm: str) -> float:
    if not a_norm or not b_norm:
        return 0.0
    if a_norm == b_norm:
        return 1.0

    # Hizli kelime Jaccard on-filtresi + SequenceMatcher.
    words_a = set(a_norm.split())
    words_b = set(b_norm.split())
    if not words_a or not words_b:
        return 0.0
    jaccard = len(words_a & words_b) / len(words_a | words_b)
    if jaccard >= 0.72:
        return jaccard
    if jaccard < 0.25:
        return jaccard
    return max(jaccard, SequenceMatcher(None, a_norm, b_norm).ratio())


class QuestionQualityFilter:
    """Mevcut tum kartlara karsi tekrar, benzerlik ve kalite kontrolu yapar."""

    def __init__(
        self,
        existing_cards: list[dict[str, Any]],
        *,
        similarity_threshold: float = 0.72,
    ) -> None:
        self._threshold = similarity_threshold
        self._existing_ids: set[str] = set()
        self._fingerprints: set[str] = set()
        self._normalized_texts: list[str] = []

        for card in existing_cards:
            self.register_existing(card)

    def register_existing(self, card: dict[str, Any]) -> None:
        card_id = str(card.get("id", "")).strip()
        if card_id:
            self._existing_ids.add(card_id)
        for field in ("template_text", "template_text_tr"):
            text = str(card.get(field, "")).strip()
            if text:
                norm = normalize_text(text)
                if norm:
                    self._fingerprints.add(text_fingerprint(text))
                    self._normalized_texts.append(norm)

    def validate_and_normalize(
        self,
        raw_item: dict[str, Any],
        *,
        expected_mode: str,
        expected_difficulty: str,
        content_version: int,
        card_id: str,
    ) -> tuple[dict[str, Any] | None, str]:
        """Kart gecerliyse normalize edilmis CardModel dict dondurur; degilse sebebini verir."""
        if expected_mode not in MODES:
            return None, f"Gecersiz mod: {expected_mode}"
        if expected_difficulty not in DIFFICULTIES:
            return None, f"Gecersiz zorluk: {expected_difficulty}"
        if card_id in self._existing_ids:
            return None, f"Cakisan card_id: {card_id}"

        text_id = str(raw_item.get("template_text", "")).strip()
        text_tr = str(raw_item.get("template_text_tr", "")).strip()
        regional_tag = str(raw_item.get("regional_tag", "umum")).strip().lower() or "umum"
        if regional_tag not in {"umum", "jaksel", "jawa", "sunda", "bali"}:
            regional_tag = "umum"

        if len(text_id) < 15 or len(text_id) > 260:
            return None, "Endonezyaca soru uzunlugu gecersiz (15-260 karakter olmali)"
        if len(text_tr) < 15 or len(text_tr) > 260:
            return None, "Turkce soru uzunlugu gecersiz (15-260 karakter olmali)"

        if contains_banned_content(text_id) or contains_banned_content(text_tr):
            return None, "Yasakli kelime veya URL tespit edildi"

        norm_id = normalize_text(text_id)
        norm_tr = normalize_text(text_tr)
        if text_fingerprint(text_id) in self._fingerprints or text_fingerprint(text_tr) in self._fingerprints:
            return None, "Birebir ayni soru daha once uretilmis"

        for existing_norm in self._normalized_texts:
            if similarity_score(norm_id, existing_norm) >= self._threshold:
                return None, "Mevcut bir soruya cok benziyor (ID)"
            if similarity_score(norm_tr, existing_norm) >= self._threshold:
                return None, "Mevcut bir soruya cok benziyor (TR)"

        tier = "bold_premium" if expected_difficulty == "dare" else "standard"
        card = {
            "id": card_id,
            "mode": expected_mode,
            "tier": tier,
            "difficulty": expected_difficulty,
            "focus": "general",
            "template_text": text_id,
            "template_text_tr": text_tr,
            "required_slots": [],
            "regional_tag": regional_tag,
            "is_user_submitted": False,
            "content_version": content_version,
            "is_active": True,
        }
        self.register_existing(card)
        return card, "ok"
