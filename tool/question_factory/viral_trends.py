"""Endonezya guncel viral haber ve trend toplayicisi ($0 maliyet, sifir harici paket).

Google Trends Indonesia RSS ve Google News Indonesia RSS kaynaklarindan
gunluk viral konulari ceker; trajedi, siddet, suistimal veya Google Play
politikalarina aykiri basliklari eleyerek esprili/sarkastik kart sorulari
icin guvenli gundem temalari uretir.
"""

from __future__ import annotations

import html
import re
import urllib.request
import xml.etree.ElementTree as ET
from typing import Any, Callable


GOOGLE_TRENDS_ID_RSS = "https://trends.google.com/trending/rss?geo=ID"
GOOGLE_NEWS_ID_RSS = "https://news.google.com/rss?hl=id&gl=ID&ceid=ID:id"
GOOGLE_NEWS_ID_ENTERTAINMENT_RSS = (
    "https://news.google.com/rss/headlines/section/topic/ENTERTAINMENT"
    "?hl=id&gl=ID&ceid=ID:id"
)

# RSS ulasilamazsa veya filtre sonrasi az konu kalirsa kullanilacak Endonezya
# guncel/viral kultur yedek konulari.
EVERGREEN_ID_VIRAL_TOPICS: tuple[str, ...] = (
    "Fenomena viral program MBG (Makan Bergizi Gratis) di sekolah dan drama review menunya di medsos",
    "Budaya war takjil dan rebutan jajanan viral yang bikin semua orang rela antre berjam-jam",
    "Drama macet Jakarta, KRL penuh sesak, dan perjuangan ojol di jam pulang kerja",
    "Tren FOMO kopi kekinian, matcha viral, dan kafe estetik buat konten doang",
    "Fenomena Gen-Z di kantor, healing tiap weekend, tapi pas tanggal tua makan mie instan",
    "Drama war tiket konser dan harga tiket yang bikin dompet nangis",
    "Kebiasaan netizen Indonesia: dikit-dikit viral, dikit-dikit spill di TikTok & X",
    "Tren flexing tipis-tipis di Instagram Story vs realita hidup sehari-hari",
)

# Trajedi, suistimal, siddet, felaket veya toksik siyasi kavga iceren haberleri
# esprili soru havuzunun disinda tutan guvenlik filtresi.
_BLOCKED_TREND_KEYWORDS: tuple[str, ...] = (
    "bunuh",
    "pembunuhan",
    "tewas",
    "meninggal",
    "wafat",
    "kecelakaan",
    "tabrakan",
    "banjir",
    "gempa",
    "tsunami",
    "longsor",
    "kebakaran",
    "korban",
    "perkosa",
    "pencabulan",
    "pelecehan",
    "narkoba",
    "teroris",
    "perang",
    "rudal",
    "bom ",
    "bunuh diri",
    "tawuran",
    "penembakan",
    "kriminal",
    "korupsi",
    "tersangka",
    "penjara",
    "judi online",
    "judol",
    "porn",
    "bokep",
    "jenazah",
    "mayat",
    "tragedi",
    "kerusuhan",
    "ricuh",
    "bentrok",
    "demonstrasi",
    "papua",
    "kapolda",
    "kapolri",
    "polisi",
    "polres",
    "polri",
    "kpk",
    "ppatk",
    "kejaksaan",
    "pengadilan",
    "vonis",
    "terdakwa",
    "penganiayaan",
    "penculikan",
    "penipuan",
    "sabu",
    "ganja",
    "konflik",
    "bencana",
    "erupsi",
    "tenggelam",
    "pembacokan",
    "begal",
    "perampokan",
    "pencurian",
    "partai",
    "politisi",
    "pilkada",
    "pemilu",
)

_SOURCE_SUFFIX_RE = re.compile(r"\s+[-|]\s+[^-|]{2,45}$")
_WHITESPACE_RE = re.compile(r"\s+")


def is_safe_viral_topic(text: str) -> bool:
    """Konunun esprili sohbet sorusuna donusturulmesi icin guvenli olup olmadigini denetler."""
    cleaned = text.strip()
    if len(cleaned) < 4 or len(cleaned) > 180:
        return False
    lowered = cleaned.lower()
    return not any(bad in lowered for bad in _BLOCKED_TREND_KEYWORDS)


def _clean_headline(raw: str) -> str:
    text = html.unescape(raw or "").strip()
    text = _SOURCE_SUFFIX_RE.sub("", text).strip()
    text = _WHITESPACE_RE.sub(" ", text)
    return text


def parse_rss_titles(xml_bytes: bytes) -> list[str]:
    """Google Trends / Google News RSS XML icinden <item><title> basliklarini cikarir."""
    titles: list[str] = []
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        return titles

    for item in root.findall(".//item"):
        title_el = item.find("title")
        if title_el is None or not title_el.text:
            continue
        cleaned = _clean_headline(title_el.text)
        if cleaned and is_safe_viral_topic(cleaned):
            titles.append(cleaned)
    return titles


def fetch_indonesian_viral_topics(
    *,
    max_items: int = 12,
    timeout_seconds: int = 10,
    opener: Callable[..., Any] | None = None,
) -> list[str]:
    """Canli Endonezya trendlerini ceker; hata olursa guvenli yedek listeye duser."""
    open_fn = opener or urllib.request.urlopen
    feeds = (
        GOOGLE_TRENDS_ID_RSS,
        GOOGLE_NEWS_ID_ENTERTAINMENT_RSS,
        GOOGLE_NEWS_ID_RSS,
    )

    collected: list[str] = []
    seen_lower: set[str] = set()

    def _add(topic: str) -> None:
        key = topic.lower()
        if key in seen_lower:
            return
        seen_lower.add(key)
        collected.append(topic)

    per_feed_cap = max(3, max_items // 3)
    for url in feeds:
        if len(collected) >= max_items:
            break
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": "KoneksiaQuestionFactory/1.0 (+https://koneksia.app)",
                "Accept": "application/rss+xml, application/xml, text/xml",
            },
            method="GET",
        )
        try:
            with open_fn(req, timeout=timeout_seconds) as resp:
                raw_bytes = resp.read()
            added_from_feed = 0
            for title in parse_rss_titles(raw_bytes):
                before = len(collected)
                _add(title)
                if len(collected) > before:
                    added_from_feed += 1
                if len(collected) >= max_items or added_from_feed >= per_feed_cap:
                    break
        except Exception as exc:
            print(f"[ViralTrends] RSS okunamadi ({url}): {exc}", flush=True)

    # Canli trendlerle birlikte MBG gibi Endonezya guncel/viral kultur konularini da harmanla.
    for fallback in EVERGREEN_ID_VIRAL_TOPICS:
        if len(collected) >= max_items:
            break
        _add(fallback)

    return collected[:max_items]
