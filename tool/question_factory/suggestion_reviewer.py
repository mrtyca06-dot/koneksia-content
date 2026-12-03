"""Koneksia Premium Soru Onerisi Otomatik Inceleyici & Arsiv Yayincisi ($0 maliyet).

Akis:
1. Firebase RTDB `question_suggestions/` dugumundeki `status == "pending_review"`
   onerilerini ceker (veya `--local-json` ile cevrimdisi test edilir).
2. 2 katmanli denetim uygular:
   - Katman 1 (Yerel Sert Filtre): Uzunluk (12-220), kufur/argo/NSFW, URL/reklam,
     politik/siyasi/dini-mezhep catismasi yasakli konulari ve mevcut havuzla
     benzerlik (>= 0.72).
   - Katman 2 (Gemini AI Editor): Usturuplu ima, nefret soylemi, anlamsizlik ve
     politik icerik kontrolu + onaylanan sorunun diger dile (ID <-> TR) dogal
     cevirisi.
3. Onaylanan sorulari `is_user_submitted: true` etiketiyle `content_cdn/packs/`
   altina yeni bir delta paketi olarak ekler ve SHA-256 `manifest.json` dosyasini
   gunceller (oyuncularin destelerine rastgele dahil olur).
4. Firebase RTDB'deki her oneriyi `status: "approved"` veya `"rejected"` ve
   `notifyAfterEpochMs = createdAtEpochMs + 20 saat` ile gunceller.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from config import DIFFICULTIES, MODES, FactoryConfig
from quality_filter import (
    QuestionQualityFilter,
    check_suggestion_safety,
    normalize_text,
    similarity_score,
)

TWENTY_HOURS_MS = 20 * 60 * 60 * 1000


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout: int = 30,
) -> Any:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json; charset=utf-8"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    ctx = ssl.create_default_context()
    with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
        raw = resp.read().decode("utf-8")
        return json.loads(raw) if raw.strip() else None


def _rtdb_url(base_url: str, path: str, auth_token: str) -> str:
    clean_base = base_url.rstrip("/")
    clean_path = path.strip("/")
    url = f"{clean_base}/{clean_path}.json"
    if auth_token:
        sep = "&" if "?" in url else "?"
        url = f"{url}{sep}auth={urllib.parse.quote(auth_token)}"
    return url


def _review_with_gemini(
    *,
    api_key: str,
    model: str,
    question_text: str,
    language: str,
    mode: str,
    difficulty: str,
    timeout: int = 35,
) -> dict[str, Any] | None:
    """Gemini ile politik/uygunsuz icerik incelemesi + ID/TR dogal cevirisi."""
    if not api_key:
        return None

    prompt = (
        "You are the strict safety & quality editor for Koneksia, an Indonesian social "
        "conversation card game.\n"
        f"Mode: {mode} | Difficulty: {difficulty} | Input language: {language}\n"
        f"User submitted question: {json.dumps(question_text, ensure_ascii=False)}\n\n"
        "REJECT if the question contains ANY of:\n"
        "- NOT written in Bahasa Indonesia (currently ONLY Bahasa Indonesia user questions are accepted; REJECT Turkish, English-only, or other languages)\n"
        "- Profanity, insults, bullying, hate speech, harassment\n"
        "- Sexual/NSFW/explicit content\n"
        "- Politics, political parties, politicians, elections, government criticism, war, religious conflict (SARA)\n"
        "- Ads, URLs, phone numbers, spam, or gibberish/nonsense\n\n"
        "If APPROVED, polish lightly if needed and provide BOTH natural casual Indonesian "
        "(gaul/santai) as `template_text` and natural Turkish as `template_text_tr`.\n"
        "Return ONLY valid JSON with exact keys:\n"
        '{"approved": true/false, "reason": "short_code", "template_text": "...", '
        '"template_text_tr": "...", "regional_tag": "umum"}'
    )
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{urllib.parse.quote(model)}:generateContent?key={urllib.parse.quote(api_key)}"
    )
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.2,
            "responseMimeType": "application/json",
        },
    }
    try:
        resp = _http_json(url, method="POST", payload=body, timeout=timeout)
        candidates = (resp or {}).get("candidates") or []
        text = candidates[0]["content"]["parts"][0]["text"]
        parsed = json.loads(text)
        if isinstance(parsed, dict) and "approved" in parsed:
            return parsed
    except Exception as exc:
        print(f"[SuggestionReviewer] Gemini inceleme uyarisi ({model}): {exc}")
    return None


def _load_existing_cards(repo_root: Path) -> tuple[list[dict[str, Any]], int]:
    cards: list[dict[str, Any]] = []
    seed_path = repo_root / "assets" / "data" / "seed_cards.json"
    if seed_path.exists():
        data = json.loads(seed_path.read_text(encoding="utf-8"))
        if isinstance(data, list):
            cards.extend(data)

    cdn_dir = repo_root / "content_cdn"
    manifest_path = cdn_dir / "manifest.json"
    latest_version = 1
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        latest_version = max(
            int(manifest.get("version", 1)),
            int(manifest.get("latest_version", 1)),
        )

    packs_dir = cdn_dir / "packs"
    if packs_dir.exists():
        for pack_file in sorted(packs_dir.glob("delta_v*.json")):
            try:
                pack_cards = json.loads(pack_file.read_text(encoding="utf-8"))
                if isinstance(pack_cards, list):
                    cards.extend(pack_cards)
            except Exception:
                continue
    return cards, latest_version


def _publish_approved_cards(
    repo_root: Path,
    new_cards: list[dict[str, Any]],
    next_version: int,
    cdn_base_url: str,
) -> Path:
    cdn_dir = repo_root / "content_cdn"
    packs_dir = cdn_dir / "packs"
    packs_dir.mkdir(parents=True, exist_ok=True)

    pack_filename = f"delta_v{next_version}.json"
    pack_path = packs_dir / pack_filename
    pack_bytes = (json.dumps(new_cards, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    pack_path.write_bytes(pack_bytes)
    checksum = hashlib.sha256(pack_bytes).hexdigest()

    manifest_path = cdn_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {
            "latest_version": 1,
            "min_supported_app_version": "0.1.0",
            "updated_at": "",
            "packs": [],
        }

    pack_url = f"{cdn_base_url.rstrip('/')}/packs/{pack_filename}"
    manifest["version"] = next_version
    manifest["latest_version"] = next_version
    manifest["delta_url"] = pack_url
    manifest["checksum"] = checksum
    manifest["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    packs = list(manifest.get("packs") or [])
    packs.append(
        {
            "version": next_version,
            "url": pack_url,
            "checksum": checksum,
            "card_count": len(new_cards),
            "source": "premium_user_suggestions",
        }
    )
    manifest["packs"] = packs
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return pack_path


def review_suggestions(
    suggestions: dict[str, dict[str, Any]],
    *,
    existing_cards: list[dict[str, Any]],
    next_version: int,
    now_ms: int | None = None,
    gemini_api_key: str = "",
    gemini_model: str = "gemini-3.1-flash-lite",
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Bekleyen onerileri inceler; (onayli_kartlar, rtdb_guncellemeleri) dondurur."""
    now = now_ms if now_ms is not None else int(time.time() * 1000)
    q_filter = QuestionQualityFilter(existing_cards, similarity_threshold=0.72)

    approved_cards: list[dict[str, Any]] = []
    status_updates: dict[str, dict[str, Any]] = {}

    for suggestion_id, item in suggestions.items():
        if not isinstance(item, dict):
            continue
        if item.get("status") != "pending_review":
            continue

        raw_text = str(item.get("questionText", "")).strip()
        mode = str(item.get("mode", "nongkrong")).strip()
        difficulty = str(item.get("difficulty", "warm")).strip()
        language = str(item.get("language", "id")).strip().lower()
        created_ms = int(item.get("createdAtEpochMs") or now)
        notify_after_ms = int(item.get("notifyAfterEpochMs") or (created_ms + TWENTY_HOURS_MS))

        def _reject(reason: str) -> None:
            status_updates[suggestion_id] = {
                "status": "rejected",
                "rejectionReason": reason,
                "reviewedAtEpochMs": now,
                "notifyAfterEpochMs": notify_after_ms,
            }

        if mode not in MODES or difficulty not in DIFFICULTIES:
            _reject("invalid_mode_or_difficulty")
            continue
        if len(raw_text) < 12 or len(raw_text) > 220:
            _reject("invalid_length")
            continue

        is_safe, safety_reason = check_suggestion_safety(raw_text)
        if not is_safe:
            _reject(safety_reason)
            continue

        # Mevcut havuzla benzerlik kontrolu (erken red -> gereksiz AI cagrisi yok).
        norm_raw = normalize_text(raw_text)
        is_duplicate = any(
            similarity_score(norm_raw, existing_norm) >= 0.72
            for existing_norm in q_filter._normalized_texts
        )
        if is_duplicate:
            _reject("duplicate_question")
            continue

        # Katman 2: Gemini AI editor + cift dilli ceviri (API anahtari varsa).
        text_id = raw_text
        text_tr = raw_text
        regional_tag = "umum"
        if gemini_api_key:
            ai_res = _review_with_gemini(
                api_key=gemini_api_key,
                model=gemini_model,
                question_text=raw_text,
                language=language,
                mode=mode,
                difficulty=difficulty,
            )
            if ai_res is not None:
                if not bool(ai_res.get("approved")):
                    _reject(str(ai_res.get("reason") or "ai_editor_rejected"))
                    continue
                cand_id = str(ai_res.get("template_text", "")).strip()
                cand_tr = str(ai_res.get("template_text_tr", "")).strip()
                if len(cand_id) >= 12:
                    text_id = cand_id
                if len(cand_tr) >= 12:
                    text_tr = cand_tr
                regional_tag = str(ai_res.get("regional_tag", "umum")).strip().lower() or "umum"

        # Son sema + guvenlik kontrolu.
        safe_id, reason_id = check_suggestion_safety(text_id)
        safe_tr, reason_tr = check_suggestion_safety(text_tr)
        if not safe_id or not safe_tr:
            _reject(reason_id if not safe_id else reason_tr)
            continue

        card_id = f"usr_{mode}_{difficulty}_{next_version}_{len(approved_cards) + 1:03d}"
        card, err = q_filter.validate_and_normalize(
            {
                "template_text": text_id,
                "template_text_tr": text_tr,
                "regional_tag": regional_tag,
            },
            expected_mode=mode,
            expected_difficulty=difficulty,
            content_version=next_version,
            card_id=card_id,
        )
        if card is None:
            _reject(err)
            continue

        card["is_user_submitted"] = True
        approved_cards.append(card)
        status_updates[suggestion_id] = {
            "status": "approved",
            "publishedCardId": card_id,
            "reviewedAtEpochMs": now,
            "notifyAfterEpochMs": notify_after_ms,
        }

    return approved_cards, status_updates


def main() -> int:
    parser = argparse.ArgumentParser(description="Koneksia Premium Soru Onerisi Oto-Inceleyici")
    parser.add_argument("--local-json", type=str, default="", help="Yerel test JSON dosyasi")
    parser.add_argument("--dry-run", action="store_true", help="RTDB ve disk yazmadan test et")
    args = parser.parse_args()

    cfg = FactoryConfig.from_env()
    repo_root = cfg.repo_root
    existing_cards, latest_version = _load_existing_cards(repo_root)
    next_version = latest_version + 1

    rtdb_base = os.getenv(
        "FIREBASE_DATABASE_URL",
        "https://koneksia-live-default-rtdb.asia-southeast1.firebasedatabase.app",
    ).strip()
    rtdb_auth = os.getenv("FIREBASE_DATABASE_SECRET", "").strip()

    suggestions: dict[str, dict[str, Any]] = {}
    if args.local_json:
        loaded = json.loads(Path(args.local_json).read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            suggestions = loaded
    else:
        if not rtdb_auth:
            print("[SuggestionReviewer] FIREBASE_DATABASE_SECRET tanimli degil; atlandi.")
            return 0
        try:
            fetched = _http_json(_rtdb_url(rtdb_base, "question_suggestions", rtdb_auth))
            if isinstance(fetched, dict):
                suggestions = fetched
        except Exception as exc:
            print(f"[SuggestionReviewer] RTDB okuma hatasi: {exc}")
            return 1

    approved_cards, updates = review_suggestions(
        suggestions,
        existing_cards=existing_cards,
        next_version=next_version,
        gemini_api_key=cfg.gemini_api_key,
        gemini_model=cfg.gemini_fallback_models[0] if cfg.gemini_fallback_models else cfg.gemini_model,
    )

    approved_count = sum(1 for u in updates.values() if u["status"] == "approved")
    rejected_count = sum(1 for u in updates.values() if u["status"] == "rejected")
    print(
        f"[SuggestionReviewer] Incelenen: {len(updates)} | "
        f"Onaylanan: {approved_count} | Reddedilen: {rejected_count}"
    )

    if args.dry_run:
        return 0

    if approved_cards:
        pack_path = _publish_approved_cards(
            repo_root,
            approved_cards,
            next_version,
            cfg.cdn_base_url,
        )
        print(f"[SuggestionReviewer] Yeni arsiv paketi yazildi: {pack_path.name}")

    if not args.local_json and updates and rtdb_auth:
        for suggestion_id, patch in updates.items():
            try:
                _http_json(
                    _rtdb_url(rtdb_base, f"question_suggestions/{suggestion_id}", rtdb_auth),
                    method="PATCH",
                    payload=patch,
                )
            except Exception as exc:
                print(f"[SuggestionReviewer] RTDB guncelleme hatasi ({suggestion_id}): {exc}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
