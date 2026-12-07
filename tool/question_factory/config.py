"""Koneksia AI Soru Fabrikasi yapilandirma ayarlari.

Tum hassas bilgiler (API anahtari, SMTP sifresi, e-posta adresi)
ortam degiskenlerinden (GitHub Secrets / .env) okunur; koda asla yazilmaz.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


MODES: tuple[str, ...] = (
    "nongkrong",
    "pdkt",
    "menuju_halal",
    "rumah_tangga",
    "gossip_cewek",
)

DIFFICULTIES: tuple[str, ...] = (
    "chill",
    "warm",
    "spicy",
    "dare",
)

# 5 Mod x 4 Zorluk = 20 dengeli kategori kutusu (rotasyon sirasi).
BUCKETS: tuple[tuple[str, str], ...] = tuple(
    (mode, diff) for mode in MODES for diff in DIFFICULTIES
)

SUB_THEMES: tuple[str, ...] = (
    "cocukluk ve nostalji",
    "ilk izlenim ve tanisma",
    "para, kariyer ve gelecek plani",
    "sosyal medya ve dijital aliskanliklar",
    "gizli korkular ve cekinceler",
    "arkadaslik sinirlari ve sadakat",
    "tatil, macera ve spontane kararlar",
    "aile gelenekleri ve bayram anilari",
    "kiskanclik, guven ve acik iletisim",
    "gunluk kucuk mutluluklar ve rutinler",
    "itiraf edilmemis hayaller",
    "komik utanc anilari",
    "stresle basa cikma ve sabir",
    "yemek, kahve ve gece sohbetleri",
    "gelecek 5 yilda degisim",
    "affetmek ve ikinci sans",
    "kirmizi cizgiler (dealbreakers)",
    "beklenmedik iltifatlar ve takdir",
    "ikilem (would you rather) senaryolari",
    "gizli yetenekler ve tuhaf huylar",
)


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on", "evet"}


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_csv(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    items = tuple(part.strip() for part in raw.split(",") if part.strip())
    return items or default


DEFAULT_FALLBACK_MODELS: tuple[str, ...] = (
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash-lite",
)


@dataclass(frozen=True)
class FactoryConfig:
    repo_root: Path
    seed_cards_path: Path
    cdn_dir: Path
    packs_dir: Path
    manifest_path: Path
    state_path: Path

    # AI API ayarlari
    gemini_api_key: str
    gemini_model: str
    target_questions_per_run: int
    batch_size: int

    # Watchdog / Zaman asimi / Self-Reset ayarlari
    api_timeout_seconds: int
    max_run_seconds: int
    stale_lock_seconds: int
    max_consecutive_failures: int

    # CDN ayarlari
    cdn_base_url: str

    # E-posta bildirim ayarlari (SMTP)
    smtp_host: str
    smtp_port: int
    smtp_user: str
    smtp_pass: str
    alert_email_to: str
    notify_on_success: bool
    gemini_fallback_models: tuple[str, ...] = DEFAULT_FALLBACK_MODELS
    mail_webhook_url: str = ""
    mail_webhook_token: str = ""
    enable_live_viral_trends: bool = False
    viral_batch_ratio: float = 0.0

    @classmethod
    def from_env(cls, repo_root: Path | None = None) -> "FactoryConfig":
        root = (repo_root or Path(__file__).resolve().parents[2]).resolve()
        cdn_dir = Path(os.getenv("KONEKSIA_CDN_DIR", str(root / "content_cdn"))).resolve()
        return cls(
            repo_root=root,
            seed_cards_path=root / "assets" / "data" / "seed_cards.json",
            cdn_dir=cdn_dir,
            packs_dir=cdn_dir / "packs",
            manifest_path=cdn_dir / "manifest.json",
            state_path=cdn_dir / "state.json",
            gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip() or "gemini-3.8-flash",
            gemini_fallback_models=_env_csv("GEMINI_FALLBACK_MODELS", DEFAULT_FALLBACK_MODELS),
            target_questions_per_run=max(1, _env_int("TARGET_QUESTIONS_PER_RUN", 140)),
            batch_size=max(1, min(20, _env_int("BATCH_SIZE", 10))),
            api_timeout_seconds=max(10, _env_int("API_TIMEOUT_SECONDS", 45)),
            max_run_seconds=max(30, _env_int("MAX_RUN_SECONDS", 300)),
            stale_lock_seconds=max(60, _env_int("STALE_LOCK_SECONDS", 900)),
            max_consecutive_failures=max(1, _env_int("MAX_CONSECUTIVE_FAILURES", 3)),
            cdn_base_url=os.getenv(
                "CDN_BASE_URL",
                "https://raw.githubusercontent.com/mrtyca06-dot/koneksia-content/main/content_cdn",
            ).rstrip("/"),
            smtp_host=os.getenv("SMTP_HOST", "smtp.gmail.com").strip(),
            smtp_port=_env_int("SMTP_PORT", 587),
            smtp_user=os.getenv("SMTP_USER", "").strip(),
            smtp_pass=os.getenv("SMTP_PASS", "").strip(),
            alert_email_to=os.getenv("ALERT_EMAIL_TO", "muratyuca@gmail.com").strip() or "muratyuca@gmail.com",
            notify_on_success=_env_bool("NOTIFY_ON_SUCCESS", True),
            mail_webhook_url=os.getenv("MAIL_WEBHOOK_URL", "").strip(),
            mail_webhook_token=os.getenv("MAIL_WEBHOOK_TOKEN", "").strip(),
            enable_live_viral_trends=_env_bool("ENABLE_LIVE_VIRAL_TRENDS", False),
            viral_batch_ratio=max(0.0, min(1.0, _env_float("VIRAL_BATCH_RATIO", 0.0))),
        )
