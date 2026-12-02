"""Koneksia AI Soru Fabrikasi — Otomatik Birim Testleri.

Watchdog timeout, checkpoint'ten devam, takili kilit self-reset,
e-posta bildirimleri, duplicate/NSFW filtresi ve manifest/SHA-256 dogrulamasi.
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from config import FactoryConfig
from factory import run_factory
from gemini_client import GeminiQuestionClient
from notifier import EmailNotifier
from quality_filter import QuestionQualityFilter
from state_watchdog import FactoryState, StateWatchdog
from viral_trends import (
    EVERGREEN_ID_VIRAL_TOPICS,
    fetch_indonesian_viral_topics,
    is_safe_viral_topic,
    parse_rss_titles,
)


class _RecordingNotifier(EmailNotifier):
    def __init__(self, config: FactoryConfig) -> None:
        super().__init__(config)
        self.sent_emails: list[tuple[str, str]] = []

    def send(self, *, subject: str, body: str) -> bool:
        self.sent_emails.append((subject, body))
        return True


class _FakeClock:
    def __init__(self, start: float = 1_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


_MOCK_QUESTIONS: list[tuple[str, str]] = [
    (
        "Kalau kamu dikasih tiket gratis keliling Nusantara, pulau pertama yang mau kamu datangi mana?",
        "Endonezya adalarini gezmek icin ucretsiz bilet kazansan ilk hangi adaya giderdin?",
    ),
    (
        "Hal paling spontan yang pernah kamu lakukan bareng sahabat sampai sekarang masih bikin ketawa?",
        "Yakin arkadaslarinla yaptigin ve hala guldugun en spontane sey neydi?",
    ),
    (
        "Menurut kamu, tanda paling jelas kalau seseorang benar-benar tulus peduli itu apa?",
        "Sence birinin sana gercekten icten deger verdiginin en net isareti nedir?",
    ),
    (
        "Kalau boleh menghapus satu kebiasaan buruk dalam semalam, kebiasaan mana yang kamu pilih?",
        "Tek gecede bir kotu aliskanligini silebilsen hangisini secerdin?",
    ),
    (
        "Momen makan malam paling berkesan dalam hidupmu terjadi di mana dan bersama siapa?",
        "Hayatindaki en unutulmaz aksam yemegi nerede ve kiminleydi?",
    ),
    (
        "Keahlian unik apa yang diam-diam ingin kamu kuasai sebelum umur empat puluh tahun?",
        "Kirk yasina gelmeden gizlice ogrenmek istedigin ozel yetenek hangisi?",
    ),
]


class _SlowMockClient:
    """Her batch'te saati ileri sararak Watchdog Timeout senaryosunu simule eder."""

    def __init__(self, clock: _FakeClock, advance_per_call: float, start_index: int = 0) -> None:
        self._clock = clock
        self._advance = advance_per_call
        self._cursor = start_index
        self.call_count = 0

    def generate_batch(
        self,
        *,
        mode: str,
        difficulty: str,
        sub_theme: str,
        count: int,
        recent_examples: list[str],
    ) -> list[dict[str, Any]]:
        self.call_count += 1
        self._clock.advance(self._advance)
        batch: list[dict[str, Any]] = []
        for _ in range(count):
            q_id, q_tr = _MOCK_QUESTIONS[self._cursor % len(_MOCK_QUESTIONS)]
            self._cursor += 1
            batch.append(
                {
                    "template_text": q_id,
                    "template_text_tr": q_tr,
                    "regional_tag": "umum",
                }
            )
        return batch


def _make_config(tmp_dir: Path, *, target: int = 6, batch: int = 3, max_run: int = 100) -> FactoryConfig:
    seed_path = tmp_dir / "seed_cards.json"
    seed_path.write_text(
        json.dumps(
            {
                "version": 5,
                "updated_at": "2026-11-30T00:00:00Z",
                "cards": [
                    {
                        "id": "seed_001",
                        "mode": "nongkrong",
                        "tier": "standard",
                        "difficulty": "chill",
                        "focus": "general",
                        "template_text": "Siapa di antara kita yang paling sering telat kalau janjian nongkrong?",
                        "template_text_tr": "Aramizda bulusmalara en cok gec kalan kisi kim?",
                        "required_slots": [],
                        "regional_tag": "umum",
                        "is_user_submitted": False,
                        "content_version": 5,
                        "is_active": True,
                    }
                ],
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    cdn_dir = tmp_dir / "content_cdn"
    return FactoryConfig(
        repo_root=tmp_dir,
        seed_cards_path=seed_path,
        cdn_dir=cdn_dir,
        packs_dir=cdn_dir / "packs",
        manifest_path=cdn_dir / "manifest.json",
        state_path=cdn_dir / "state.json",
        gemini_api_key="test-key",
        gemini_model="gemini-2.5-flash",
        target_questions_per_run=target,
        batch_size=batch,
        api_timeout_seconds=15,
        max_run_seconds=max_run,
        stale_lock_seconds=900,
        max_consecutive_failures=2,
        cdn_base_url="https://cdn.koneksia.app/content",
        smtp_host="smtp.gmail.com",
        smtp_port=587,
        smtp_user="bot@koneksia.app",
        smtp_pass="app-pass",
        alert_email_to="admin@koneksia.app",
        notify_on_success=True,
    )


class QuestionFactoryTests(unittest.TestCase):
    def test_quality_filter_blocks_duplicates_similar_and_unsafe(self) -> None:
        existing = [
            {
                "id": "seed_001",
                "template_text": "Siapa di antara kita yang paling sering telat kalau janjian nongkrong?",
                "template_text_tr": "Aramizda bulusmalara en cok gec kalan kisi kim?",
            }
        ]
        qf = QuestionQualityFilter(existing)

        # 1. Birebir tekrar engellenmeli
        card, reason = qf.validate_and_normalize(
            {
                "template_text": "Siapa di antara kita yang paling sering telat kalau janjian nongkrong?",
                "template_text_tr": "Bulusmalara en cok kim gec kalir?",
            },
            expected_mode="nongkrong",
            expected_difficulty="chill",
            content_version=6,
            card_id="ai_001",
        )
        self.assertIsNone(card)
        self.assertIn("ayni", reason.lower())

        # 2. URL iceren icerik engellenmeli
        card_url, reason_url = qf.validate_and_normalize(
            {
                "template_text": "Cek link ini dulu https://spam.example.com buat hadiah seru!",
                "template_text_tr": "Bu linke tikla ve hediye kazan hemen!",
            },
            expected_mode="pdkt",
            expected_difficulty="warm",
            content_version=6,
            card_id="ai_002",
        )
        self.assertIsNone(card_url)
        self.assertIn("yasakli", reason_url.lower())

        # 3. Gecerli dare karti bold_premium olmali
        valid_card, ok_reason = qf.validate_and_normalize(
            {
                "template_text": "Kalau kamu harus jujur satu hal yang bikin deg-degan hari ini, apa itu?",
                "template_text_tr": "Bugun kalbini en cok hizlandiran durust bir itiraf yapsan ne derdin?",
                "regional_tag": "jaksel",
            },
            expected_mode="pdkt",
            expected_difficulty="dare",
            content_version=6,
            card_id="ai_003",
        )
        self.assertIsNotNone(valid_card)
        self.assertEqual(ok_reason, "ok")
        assert valid_card is not None
        self.assertEqual(valid_card["tier"], "bold_premium")
        self.assertEqual(valid_card["difficulty"], "dare")

    def test_watchdog_timeout_saves_checkpoint_sends_mail_and_resumes_next_run(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = _make_config(Path(td), target=6, batch=3, max_run=50)
            clock = _FakeClock()
            notifier = _RecordingNotifier(cfg)
            wd = StateWatchdog(cfg.state_path, max_run_seconds=50, stale_lock_seconds=900, clock=clock)
            # Ilk batch 60 sn sursun -> 3 kart uretilir, 2. tur basinda WatchdogTimeoutError firlar!
            slow_client = _SlowMockClient(clock, advance_per_call=60.0)

            rc1 = run_factory(cfg, client=slow_client, notifier=notifier, watchdog=wd)
            self.assertEqual(rc1, 2)  # Timeout kodu
            self.assertFalse(cfg.manifest_path.exists())  # Yarim paket yayinlanmaz

            saved = wd.load_state()
            self.assertEqual(saved.status, "interrupted_timeout")
            self.assertEqual(len(saved.pending_cards), 3)  # Ilk 3 kart hafizada korundu!
            self.assertEqual(saved.last_bucket_index, 1)
            self.assertEqual(saved.reset_count, 1)
            self.assertEqual(len(notifier.sent_emails), 1)
            self.assertIn("Watchdog Reset", notifier.sent_emails[0][0])

            # 2. calisma: hizli istemci ile kaldigi yerden (3 kart hazir) 3 kart daha uretip v6 yayinlar!
            fast_client = _SlowMockClient(clock, advance_per_call=5.0, start_index=3)
            wd2 = StateWatchdog(cfg.state_path, max_run_seconds=50, stale_lock_seconds=900, clock=clock)
            rc2 = run_factory(cfg, client=fast_client, notifier=notifier, watchdog=wd2)
            self.assertEqual(rc2, 0)
            self.assertEqual(fast_client.call_count, 1)  # Sadece eksik 3 kart icin 1 cagri yapti!

            # Manifest + delta paketi + SHA-256 dogrulamasi
            manifest = json.loads(cfg.manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["version"], 6)
            self.assertTrue(manifest["delta_url"].startswith("https://"))
            pack_path = cfg.packs_dir / "delta_v6.json"
            self.assertTrue(pack_path.exists())
            expected_sha = hashlib.sha256(pack_path.read_bytes()).hexdigest()
            self.assertEqual(manifest["checksum"], expected_sha)

            pack_data = json.loads(pack_path.read_text(encoding="utf-8"))
            self.assertEqual(len(pack_data["cards"]), 6)

            # Basari maili de gonderildi (toplam 2 mail: 1 timeout + 1 basari)
            self.assertEqual(len(notifier.sent_emails), 2)
            self.assertIn("Basarili: v6", notifier.sent_emails[1][0])

    def test_stale_lock_triggers_automatic_self_reset_and_recovery_mail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = _make_config(Path(td), target=3, batch=3, max_run=100)
            clock = _FakeClock(start=2_000_000.0)
            wd = StateWatchdog(cfg.state_path, max_run_seconds=100, stale_lock_seconds=900, clock=clock)

            # Onceki calisma 20 dakika (1200 sn) once takili kalmis gibi kilitli state yaz.
            stuck_state = FactoryState(
                status="running",
                run_id="crashed_run_99",
                started_at_epoch=clock.now - 1200,
                last_heartbeat_epoch=clock.now - 1200,
                last_bucket_index=7,
            )
            wd.save_state(stuck_state)

            notifier = _RecordingNotifier(cfg)
            rc = run_factory(cfg, dry_run=True, notifier=notifier, watchdog=wd)
            self.assertEqual(rc, 0)

            # 1 kurtarma maili + 1 basari maili gitmis olmali
            self.assertEqual(len(notifier.sent_emails), 2)
            self.assertIn("Otomatik Reset", notifier.sent_emails[0][0])
            self.assertIn("Basarili: v6", notifier.sent_emails[1][0])

            final_state = wd.load_state()
            self.assertEqual(final_state.status, "idle")
            self.assertEqual(final_state.reset_count, 1)
            self.assertEqual(final_state.last_bucket_index, 8)  # 7'den devam edip 8'e ilerledi

    def test_gemini_client_falls_back_on_503_and_remembers_working_model(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = _make_config(Path(td))
            cfg = FactoryConfig(
                **{
                    **cfg.__dict__,
                    "gemini_model": "gemini-3.8-flash",
                    "gemini_fallback_models": ("gemini-3.8-flash-lite", "gemini-2.5-flash-lite"),
                }
            )
            called_urls: list[str] = []

            class _FakeResp:
                def __init__(self, payload: dict[str, Any]) -> None:
                    self._raw = json.dumps(payload).encode("utf-8")

                def read(self) -> bytes:
                    return self._raw

                def __enter__(self) -> "_FakeResp":
                    return self

                def __exit__(self, *args: object) -> None:
                    return None

            def fake_opener(req: Any, timeout: int = 15) -> _FakeResp:
                called_urls.append(req.full_url)
                if "gemini-3.8-flash:" in req.full_url:
                    raise urllib.error.HTTPError(
                        req.full_url,
                        503,
                        "Service Unavailable",
                        hdrs=None,
                        fp=io.BytesIO(b'{"error":{"status":"UNAVAILABLE"}}'),
                    )
                return _FakeResp(
                    {
                        "candidates": [
                            {
                                "content": {
                                    "parts": [
                                        {
                                            "text": json.dumps(
                                                [
                                                    {
                                                        "template_text": "Kalau lagi capek banget, hal sederhana apa yang bikin mood kamu balik?",
                                                        "template_text_tr": "Cok yorgun oldugunda modunu geri getiren en basit sey nedir?",
                                                        "regional_tag": "umum",
                                                    }
                                                ]
                                            )
                                        }
                                    ]
                                }
                            }
                        ]
                    }
                )

            client = GeminiQuestionClient(cfg, opener=fake_opener, sleep_fn=lambda _: None)
            batch1 = client.generate_batch(
                mode="nongkrong",
                difficulty="chill",
                sub_theme="gunluk",
                count=1,
                recent_examples=[],
            )
            self.assertEqual(len(batch1), 1)
            self.assertEqual(client.active_model, "gemini-3.8-flash-lite")

            # Ikinci cagrida dogrudan calisan yedek modelle baslamali (503 veren modele donmemeli)
            called_urls.clear()
            batch2 = client.generate_batch(
                mode="pdkt",
                difficulty="warm",
                sub_theme="tanisma",
                count=1,
                recent_examples=[],
            )
            self.assertEqual(len(batch2), 1)
            self.assertEqual(len(called_urls), 1)
            self.assertIn("gemini-3.8-flash-lite:", called_urls[0])

    def test_gemini_client_auto_discovers_flash_model_when_configured_models_fail(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = _make_config(Path(td))
            cfg = FactoryConfig(
                **{
                    **cfg.__dict__,
                    "gemini_model": "gemini-old-404",
                    "gemini_fallback_models": ("gemini-busy-503",),
                }
            )

            class _FakeResp:
                def __init__(self, payload: dict[str, Any]) -> None:
                    self._raw = json.dumps(payload).encode("utf-8")

                def read(self) -> bytes:
                    return self._raw

                def __enter__(self) -> "_FakeResp":
                    return self

                def __exit__(self, *args: object) -> None:
                    return None

            def fake_opener(req: Any, timeout: int = 15) -> _FakeResp:
                if req.full_url.endswith("/v1beta/models?key=test-key"):
                    return _FakeResp(
                        {
                            "models": [
                                {
                                    "name": "models/gemini-3.9-flash-lite",
                                    "supportedGenerationMethods": ["generateContent"],
                                },
                                {
                                    "name": "models/gemini-embedding-001",
                                    "supportedGenerationMethods": ["embedContent"],
                                },
                            ]
                        }
                    )
                if "gemini-old-404:" in req.full_url:
                    raise urllib.error.HTTPError(req.full_url, 404, "Not Found", hdrs=None, fp=io.BytesIO(b"404"))
                if "gemini-busy-503:" in req.full_url:
                    raise urllib.error.HTTPError(req.full_url, 503, "Busy", hdrs=None, fp=io.BytesIO(b"503"))
                return _FakeResp(
                    {
                        "candidates": [
                            {
                                "content": {
                                    "parts": [
                                        {
                                            "text": json.dumps(
                                                [
                                                    {
                                                        "template_text": "Kapan terakhir kali kamu ketawa sampai lupa waktu bareng teman?",
                                                        "template_text_tr": "En son ne zaman arkadaslarinla zamani unutup kahkahalarla guldun?",
                                                        "regional_tag": "umum",
                                                    }
                                                ]
                                            )
                                        }
                                    ]
                                }
                            }
                        ]
                    }
                )

            client = GeminiQuestionClient(cfg, opener=fake_opener, sleep_fn=lambda _: None)
            batch = client.generate_batch(
                mode="nongkrong",
                difficulty="chill",
                sub_theme="nostalji",
                count=1,
                recent_examples=[],
            )
            self.assertEqual(len(batch), 1)
            self.assertEqual(client.active_model, "gemini-3.9-flash-lite")

    def test_email_notifier_sends_via_https_webhook(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = _make_config(Path(td))
            cfg = FactoryConfig(
                **{
                    **cfg.__dict__,
                    "smtp_pass": "",
                    "mail_webhook_url": "https://script.google.com/macros/s/test-deploy/exec",
                    "mail_webhook_token": "secret-tok-123",
                    "alert_email_to": "muratyuca@gmail.com",
                }
            )
            captured: dict[str, Any] = {}

            class _FakeWebhookResp:
                status = 200

                def read(self) -> bytes:
                    return b'{"ok": true}'

                def __enter__(self) -> "_FakeWebhookResp":
                    return self

                def __exit__(self, *args: object) -> None:
                    return None

            def fake_opener(req: Any, timeout: int = 25) -> _FakeWebhookResp:
                captured["url"] = req.full_url
                captured["payload"] = json.loads(req.data.decode("utf-8"))
                return _FakeWebhookResp()

            notifier = EmailNotifier(cfg, opener=fake_opener)
            ok = notifier.send(subject="Test Baslik", body="Test icerik")
            self.assertTrue(ok)
            self.assertEqual(captured["url"], "https://script.google.com/macros/s/test-deploy/exec")
            self.assertEqual(captured["payload"]["token"], "secret-tok-123")
            self.assertEqual(captured["payload"]["to"], "muratyuca@gmail.com")
            self.assertEqual(captured["payload"]["subject"], "Test Baslik")

    def test_default_config_targets_40_questions_and_viral_trends_filter(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = FactoryConfig.from_env(Path(td))
            self.assertEqual(cfg.target_questions_per_run, 40)
            self.assertEqual(cfg.batch_size, 8)
            self.assertTrue(cfg.enable_live_viral_trends)

        # RSS ayristirma ve guvenlik filtresi (MBG gecer, trajedi/suc elenir)
        sample_rss = b"""<?xml version="1.0" encoding="UTF-8"?>
        <rss version="2.0"><channel>
          <item><title>Viral Menu MBG di Sekolah Bikin Netizen Ramai Review - Detik.com</title></item>
          <item><title>Kecelakaan Maut Tewaskan 3 Orang di Tol - Kompas.com</title></item>
          <item><title>Tren Kopi Matcha Jaksel Antre 2 Jam - CNN Indonesia</title></item>
        </channel></rss>"""
        parsed = parse_rss_titles(sample_rss)
        self.assertEqual(len(parsed), 2)
        self.assertIn("MBG", parsed[0])
        self.assertNotIn("Detik.com", parsed[0])
        self.assertTrue(is_safe_viral_topic("Program MBG di sekolah viral"))
        self.assertFalse(is_safe_viral_topic("Kasus pembunuhan dan narkoba"))

        # RSS basarisiz olursa MBG dahil yedek listeye dusmeli
        def broken_opener(*args: Any, **kwargs: Any) -> Any:
            raise OSError("offline")

        fallback_topics = fetch_indonesian_viral_topics(max_items=5, opener=broken_opener)
        self.assertEqual(len(fallback_topics), 5)
        self.assertEqual(fallback_topics[0], EVERGREEN_ID_VIRAL_TOPICS[0])

    def test_gemini_prompt_includes_sarcastic_viral_instructions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cfg = _make_config(Path(td))
            client = GeminiQuestionClient(cfg)
            prompt = client._build_prompt(
                mode="nongkrong",
                difficulty="warm",
                sub_theme="yemek",
                count=5,
                recent_examples=[],
                viral_topic="Viral menu MBG di sekolah",
            )
            self.assertIn("Viral menu MBG di sekolah", prompt)
            self.assertIn("sarkastik", prompt.lower())


if __name__ == "__main__":
    unittest.main()
