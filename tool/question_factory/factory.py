"""Koneksia AI Soru Fabrikasi — Ana Orkestrator.

Kullanim:
  python tool/question_factory/factory.py
  python tool/question_factory/factory.py --dry-run
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Script hem repo kokunden hem kendi klasorunden calistirilabilsin.
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from config import BUCKETS, SUB_THEMES, FactoryConfig
from gemini_client import GeminiApiError, GeminiQuestionClient
from notifier import EmailNotifier
from quality_filter import QuestionQualityFilter
from state_watchdog import StateWatchdog, WatchdogTimeoutError
from viral_trends import EVERGREEN_ID_VIRAL_TOPICS, fetch_indonesian_viral_topics


def _load_json_safe(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    raw = path.read_text(encoding="utf-8-sig")
    data = json.loads(raw)
    return data if isinstance(data, dict) else {}


def load_all_existing_cards(config: FactoryConfig) -> tuple[list[dict[str, Any]], int]:
    """seed_cards.json + content_cdn/packs/delta_v*.json dosyalarini yukler."""
    cards: list[dict[str, Any]] = []
    highest_version = 1

    seed_data = _load_json_safe(config.seed_cards_path)
    if seed_data:
        highest_version = max(highest_version, int(seed_data.get("version", 1)))
        cards.extend(seed_data.get("cards", []))

    manifest_data = _load_json_safe(config.manifest_path)
    if manifest_data:
        highest_version = max(highest_version, int(manifest_data.get("version", 1)))

    if config.packs_dir.exists():
        for pack_file in sorted(config.packs_dir.glob("delta_v*.json")):
            pack_data = _load_json_safe(pack_file)
            highest_version = max(highest_version, int(pack_data.get("version", 1)))
            cards.extend(pack_data.get("cards", []))

    return cards, highest_version


def publish_delta_pack(
    config: FactoryConfig,
    *,
    cards: list[dict[str, Any]],
    new_version: int,
) -> tuple[Path, str, str]:
    """Yeni delta_vN.json paketini ve Koneksia ContentManifest uyumlu manifest.json'u yazar."""
    config.packs_dir.mkdir(parents=True, exist_ok=True)
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    pack_filename = f"delta_v{new_version}.json"
    pack_path = config.packs_dir / pack_filename
    pack_payload = {
        "version": new_version,
        "updated_at": now_iso,
        "cards": cards,
    }
    pack_bytes = json.dumps(pack_payload, ensure_ascii=False, indent=2).encode("utf-8")
    pack_path.write_bytes(pack_bytes)

    checksum = hashlib.sha256(pack_bytes).hexdigest()
    delta_url = f"{config.cdn_base_url}/packs/{pack_filename}"

    manifest_payload = {
        "version": new_version,
        "updated_at": now_iso,
        "delta_url": delta_url,
        "checksum": checksum,
    }
    manifest_tmp = config.manifest_path.with_suffix(".json.tmp")
    manifest_tmp.write_text(
        json.dumps(manifest_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    manifest_tmp.replace(config.manifest_path)
    return pack_path, delta_url, checksum


_DRY_RUN_TEMPLATES: tuple[tuple[str, str], ...] = (
    (
        "Kalau besok kamu bangun di kota asing tanpa rencana, hal pertama yang langsung kamu lakukan apa?",
        "Yarin hic plan yapmadan yabanci bir sehirde uyansan yapacagin ilk sey ne olurdu?",
    ),
    (
        "Kebiasaan kecil orang lain apa yang diam-diam bikin kamu langsung tersenyum sepanjang hari?",
        "Baskalarinin hangi kucuk aliskanligi seni gun boyu gizlice gulumsetiyor?",
    ),
    (
        "Pernah nggak kamu menolak peluang besar lalu bertahun-tahun kemudian bersyukur karena keputusan itu?",
        "Buyuk bir firsati reddedip yillar sonra iyi ki reddetmisim dedigin bir an oldu mu?",
    ),
    (
        "Makanan sederhana apa yang paling cepat mengembalikan mood kamu saat lagi capek banget?",
        "Cok yorgun oldugunda modunu en hizli yukselten sade yemek hangisi?",
    ),
    (
        "Kalau bisa mengirim pesan singkat ke dirimu lima tahun lalu, kalimat apa yang akan kamu tulis?",
        "Bes yil onceki haline kisa bir mesaj gonderebilsen ne yazardin?",
    ),
    (
        "Lagu lama mana yang sekali diputar langsung mengingatkan kamu pada satu kenangan spesifik?",
        "Caldigi anda seni tek bir ozel aniya goturen eski sarki hangisi?",
    ),
)


def _generate_dry_run_batch(
    *,
    mode: str,
    difficulty: str,
    sub_theme: str,
    count: int,
    seed_offset: int,
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for i in range(count):
        idx = seed_offset + i
        base_id, base_tr = _DRY_RUN_TEMPLATES[idx % len(_DRY_RUN_TEMPLATES)]
        items.append(
            {
                "template_text": f"{base_id} (Tema: {sub_theme} #{idx + 1})",
                "template_text_tr": f"{base_tr} (Tema: {sub_theme} #{idx + 1})",
                "regional_tag": "umum",
            }
        )
    return items


def run_factory(
    config: FactoryConfig,
    *,
    dry_run: bool = False,
    client: Any | None = None,
    notifier: EmailNotifier | None = None,
    watchdog: StateWatchdog | None = None,
) -> int:
    """Soru uretim dongusunu watchdog + checkpoint + mail korumasiyla calistirir."""
    mail = notifier or EmailNotifier(config)
    wd = watchdog or StateWatchdog(
        state_path=config.state_path,
        max_run_seconds=config.max_run_seconds,
        stale_lock_seconds=config.stale_lock_seconds,
    )

    lock = wd.acquire_or_reset_lock()
    if not lock.acquired:
        print(f"[Factory] Atlandi: {lock.reason}")
        return 0

    state = lock.state
    if lock.recovered_from_stall:
        print(f"[Factory] SELF-RESET: {lock.reason}")
        mail.notify_stall_recovery(
            run_id=state.run_id,
            reason=lock.reason,
            saved_pending_count=len(state.pending_cards),
            next_bucket_index=state.last_bucket_index,
            reset_count=state.reset_count,
        )

    existing_cards, highest_version = load_all_existing_cards(config)
    new_version = highest_version + 1
    q_filter = QuestionQualityFilter(existing_cards + state.pending_cards)
    ai_client = client or GeminiQuestionClient(config)

    viral_topics: list[str] = []
    if config.enable_live_viral_trends and config.viral_batch_ratio > 0:
        if dry_run or client is not None:
            viral_topics = list(EVERGREEN_ID_VIRAL_TOPICS)
        else:
            viral_topics = fetch_indonesian_viral_topics(
                max_items=12,
                timeout_seconds=min(12, config.api_timeout_seconds),
            )
            print(f"[Factory] Canli Endonezya viral gundem hazir: {len(viral_topics)} konu", flush=True)

    client_accepts_viral = False
    try:
        sig = inspect.signature(ai_client.generate_batch)
        client_accepts_viral = "viral_topic" in sig.parameters
    except (TypeError, ValueError):
        client_accepts_viral = False

    consecutive_failures = 0
    seq_counter = len(state.pending_cards)
    viral_target = (
        int(config.target_questions_per_run * config.viral_batch_ratio + 1e-9)
        if (viral_topics and config.viral_batch_ratio > 0 and (dry_run or client_accepts_viral))
        else 0
    )
    normal_target = max(0, config.target_questions_per_run - viral_target)
    viral_generated = 0
    normal_generated = len(state.pending_cards)
    viral_topic_cursor = 0

    try:
        while len(state.pending_cards) < config.target_questions_per_run:
            wd.heartbeat_and_check(state)

            bucket_idx = state.last_bucket_index % len(BUCKETS)
            mode, difficulty = BUCKETS[bucket_idx]
            remaining_needed = config.target_questions_per_run - len(state.pending_cards)
            sub_theme = random.choice(SUB_THEMES)

            # Hedefin tam %25'i (40 soruda 10 soru) Endonezya viral gundeminden,
            # kalan %75'i (30 soru) normal temalardan uretilir.
            selected_viral_topic: str | None = None
            normal_remaining = max(0, normal_target - normal_generated)
            viral_remaining = max(0, viral_target - viral_generated)
            if normal_remaining > 0:
                batch_count = min(config.batch_size, remaining_needed, normal_remaining)
            elif viral_remaining > 0 and viral_topics:
                selected_viral_topic = viral_topics[viral_topic_cursor % len(viral_topics)]
                viral_topic_cursor += 1
                batch_count = min(config.batch_size, remaining_needed, viral_remaining)
            else:
                batch_count = min(config.batch_size, remaining_needed)

            recent_examples = [
                str(c.get("template_text", ""))
                for c in (existing_cards + state.pending_cards)
                if c.get("mode") == mode and c.get("difficulty") == difficulty
            ][-8:]

            try:
                if dry_run:
                    raw_batch = _generate_dry_run_batch(
                        mode=mode,
                        difficulty=difficulty,
                        sub_theme=selected_viral_topic or sub_theme,
                        count=batch_count,
                        seed_offset=seq_counter + state.total_generated_lifetime,
                    )
                else:
                    gen_kwargs: dict[str, Any] = {
                        "mode": mode,
                        "difficulty": difficulty,
                        "sub_theme": sub_theme,
                        "count": batch_count,
                        "recent_examples": recent_examples,
                    }
                    if client_accepts_viral and selected_viral_topic:
                        gen_kwargs["viral_topic"] = selected_viral_topic
                    raw_batch = ai_client.generate_batch(**gen_kwargs)
                consecutive_failures = 0
            except GeminiApiError as exc:
                consecutive_failures += 1
                print(f"[Factory] API hatasi ({consecutive_failures}/{config.max_consecutive_failures}): {exc}")
                if consecutive_failures >= config.max_consecutive_failures:
                    raise
                continue

            accepted_in_batch = 0
            for raw_item in raw_batch:
                if len(state.pending_cards) >= config.target_questions_per_run:
                    break
                seq_counter += 1
                card_id = f"ai_{mode}_{difficulty}_v{new_version}_{seq_counter:04d}"
                card, reason = q_filter.validate_and_normalize(
                    raw_item,
                    expected_mode=mode,
                    expected_difficulty=difficulty,
                    content_version=new_version,
                    card_id=card_id,
                )
                if card is not None:
                    state.pending_cards.append(card)
                    accepted_in_batch += 1
                else:
                    print(f"[Factory] Kart elendi ({mode}/{difficulty}): {reason}")

            if selected_viral_topic is not None:
                viral_generated += accepted_in_batch
            else:
                normal_generated += accepted_in_batch

            # Kaldigi kategoriyi bir sonraki tura ilerlet ve aninda diske yaz (checkpoint!).
            state.last_bucket_index = (bucket_idx + 1) % len(BUCKETS)
            wd.save_state(state)
            print(
                f"[Factory] {mode}/{difficulty} -> +{accepted_in_batch} kart "
                f"(toplam hazir: {len(state.pending_cards)}/{config.target_questions_per_run})"
            )

        # Hedef tamamlandi -> yeni delta paketini ve manifest.json'u yayinla.
        _, delta_url, _ = publish_delta_pack(
            config,
            cards=state.pending_cards,
            new_version=new_version,
        )
        published_count = len(state.pending_cards)
        total_pool = len(existing_cards) + published_count
        elapsed = wd.elapsed_seconds()
        wd.mark_completed(state, published_count=published_count)

        print(
            f"[Factory] TAMAMLANDI: v{new_version} (+{published_count} kart, "
            f"toplam havuz: {total_pool}, sure: {elapsed:.1f} sn)"
        )
        mail.notify_success(
            run_id=state.run_id,
            new_version=new_version,
            added_count=published_count,
            total_pool_count=total_pool,
            elapsed_seconds=elapsed,
            delta_url=delta_url,
        )
        return 0

    except WatchdogTimeoutError as exc:
        print(f"[Factory] WATCHDOG TIMEOUT: {exc}")
        wd.mark_interrupted(
            state,
            status="interrupted_timeout",
            error_message=str(exc),
        )
        mail.notify_timeout_or_error(
            run_id=state.run_id,
            event_title="Sure Asimi (Watchdog Reset)",
            error_message=str(exc),
            saved_pending_count=len(state.pending_cards),
            last_bucket_index=state.last_bucket_index,
            reset_count=state.reset_count,
        )
        return 2

    except Exception as exc:
        print(f"[Factory] BEKLENMEDIK HATA: {exc}")
        wd.mark_interrupted(
            state,
            status="interrupted_error",
            error_message=str(exc),
        )
        mail.notify_timeout_or_error(
            run_id=state.run_id,
            event_title="API / Sistem Hatasi",
            error_message=str(exc),
            saved_pending_count=len(state.pending_cards),
            last_bucket_index=state.last_bucket_index,
            reset_count=state.reset_count,
        )
        return 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Koneksia AI Soru Fabrikasi")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Gercek Gemini API cagrisi yapmadan ornek sorularla yerel test calistirir.",
    )
    args = parser.parse_args()
    config = FactoryConfig.from_env()
    return run_factory(config, dry_run=args.dry_run)


if __name__ == "__main__":
    raise SystemExit(main())
