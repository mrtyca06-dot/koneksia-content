"""SMTP uzerinden Turkce bilgi ve uyari e-postasi gonderici.

Gmail (App Password) veya herhangi bir standart STARTTLS SMTP sunucusuyla
sifir maliyetle calisir. SMTP ayarlari girilmemisse sistemi durdurmaz,
yalnizca konsola bilgi yazar.
"""

from __future__ import annotations

import json
import smtplib
import ssl
import urllib.request
from email.message import EmailMessage
from typing import Any, Callable

from config import FactoryConfig


class EmailNotifier:
    def __init__(
        self,
        config: FactoryConfig,
        *,
        opener: Callable[..., Any] | None = None,
    ) -> None:
        self._config = config
        self._opener = opener or urllib.request.urlopen

    @property
    def has_webhook(self) -> bool:
        return bool(self._config.mail_webhook_url and self._config.alert_email_to)

    @property
    def has_smtp(self) -> bool:
        return bool(
            self._config.smtp_host
            and self._config.smtp_user
            and self._config.smtp_pass
            and self._config.alert_email_to
        )

    @property
    def is_configured(self) -> bool:
        return self.has_webhook or self.has_smtp

    def send(self, *, subject: str, body: str) -> bool:
        """E-posta gonderir. Oncelikle HTTPS Webhook (port 443), yoksa SMTP (587/465) kullanir."""
        if not self.is_configured:
            print(f"[EmailNotifier] Mail ayarlari eksik; mail atlandi. Konu: {subject}")
            return False

        if self.has_webhook:
            if self._send_via_webhook(subject=subject, body=body):
                return True
            if not self.has_smtp:
                return False
            print("[EmailNotifier] Webhook basarisiz; SMTP yedegine geciliyor...")

        return self._send_via_smtp(subject=subject, body=body)

    def _send_via_webhook(self, *, subject: str, body: str) -> bool:
        payload = {
            "token": self._config.mail_webhook_token,
            "to": self._config.alert_email_to,
            "subject": subject,
            "body": body,
        }
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self._config.mail_webhook_url,
            data=data,
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
        try:
            with self._opener(req, timeout=25) as resp:
                status = getattr(resp, "status", 200)
                resp_text = resp.read().decode("utf-8", errors="ignore").strip()
            if status >= 400:
                print(f"[EmailNotifier] Webhook HTTP {status}: {resp_text[:200]}")
                return False
            # Google Apps Script JSON yaniti donduyse ok:false kontrolu yap
            if resp_text.startswith("{"):
                parsed = json.loads(resp_text)
                if parsed.get("ok") is False:
                    print(f"[EmailNotifier] Webhook hatasi: {parsed.get('error', resp_text[:200])}")
                    return False
            print(
                f"[EmailNotifier] Mail gonderildi (HTTPS Webhook) -> "
                f"{self._config.alert_email_to} ({subject})"
            )
            return True
        except Exception as exc:
            print(f"[EmailNotifier] Webhook gonderilemedi: {exc}")
            return False

    def _send_via_smtp(self, *, subject: str, body: str) -> bool:
        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = self._config.smtp_user
        msg["To"] = self._config.alert_email_to
        msg.set_content(body)

        smtp_pass = self._config.smtp_pass.replace(" ", "").strip()
        ssl_ctx = ssl.create_default_context()

        # Oncelikli mod: 465 ise SMTP_SSL, degilse STARTTLS; basarisiz olursa diger porta otomatik yedek gecis.
        attempts: list[tuple[str, int]] = (
            [("ssl", 465), ("starttls", 587)]
            if self._config.smtp_port == 465
            else [("starttls", self._config.smtp_port), ("ssl", 465)]
        )

        last_exc: Exception | None = None
        for mode, port in attempts:
            try:
                if mode == "ssl":
                    with smtplib.SMTP_SSL(
                        self._config.smtp_host,
                        port,
                        timeout=20,
                        context=ssl_ctx,
                    ) as server:
                        server.ehlo()
                        server.login(self._config.smtp_user, smtp_pass)
                        server.send_message(msg)
                else:
                    with smtplib.SMTP(
                        self._config.smtp_host,
                        port,
                        timeout=20,
                    ) as server:
                        server.ehlo()
                        server.starttls(context=ssl_ctx)
                        server.ehlo()
                        server.login(self._config.smtp_user, smtp_pass)
                        server.send_message(msg)
                print(
                    f"[EmailNotifier] Mail gonderildi ({mode.upper()}:{port}) -> "
                    f"{self._config.alert_email_to} ({subject})"
                )
                return True
            except Exception as exc:
                last_exc = exc
                print(f"[EmailNotifier] {mode.upper()}:{port} denemesi basarisiz ({exc})")
                continue

        print(f"[EmailNotifier] Mail gonderilemedi: {last_exc}")
        return False

    def notify_stall_recovery(
        self,
        *,
        run_id: str,
        reason: str,
        saved_pending_count: int,
        next_bucket_index: int,
        reset_count: int,
    ) -> bool:
        subject = f"[Koneksia Soru Fabrikasi] Uyari: Takilma Tespit Edildi & Otomatik Reset (#{reset_count})"
        body = (
            "Merhaba,\n\n"
            "Koneksia AI Soru Fabrikasi onceki calismada takili kalan bir islem tespit etti "
            "ve sistem kendini otomatik olarak resetleyip kaldigi yerden devam etti.\n\n"
            f"- Yeni Calisma ID : {run_id}\n"
            f"- Sebep           : {reason}\n"
            f"- Kurtarilan Kart : {saved_pending_count} adet (hafizadan devam)\n"
            f"- Kalinan Kategori: #{next_bucket_index}\n"
            f"- Toplam Reset    : {reset_count}\n\n"
            "Ek bir islem yapmaniza gerek yoktur; sistem kendini toparladi.\n"
        )
        return self.send(subject=subject, body=body)

    def notify_timeout_or_error(
        self,
        *,
        run_id: str,
        event_title: str,
        error_message: str,
        saved_pending_count: int,
        last_bucket_index: int,
        reset_count: int,
    ) -> bool:
        subject = f"[Koneksia Soru Fabrikasi] {event_title} - Checkpoint Kaydedildi"
        body = (
            "Merhaba,\n\n"
            f"Koneksia AI Soru Fabrikasi calismasi '{event_title}' nedeniyle guvenli sekilde durduruldu.\n"
            "Kaldigi yer hafizaya alindi ve kilit temizlendi; bir sonraki zamanlanmis calismada "
            "kaldigi yerden devam edecektir.\n\n"
            f"- Calisma ID      : {run_id}\n"
            f"- Detay           : {error_message}\n"
            f"- Hafizadaki Kart : {saved_pending_count} adet (kaybolmadi)\n"
            f"- Kalinan Kategori: #{last_bucket_index}\n"
            f"- Toplam Reset    : {reset_count}\n"
        )
        return self.send(subject=subject, body=body)

    def notify_success(
        self,
        *,
        run_id: str,
        new_version: int,
        added_count: int,
        total_pool_count: int,
        elapsed_seconds: float,
        delta_url: str,
    ) -> bool:
        if not self._config.notify_on_success:
            return False
        subject = f"[Koneksia Soru Fabrikasi] Basarili: v{new_version} (+{added_count} Yeni Soru)"
        body = (
            "Merhaba,\n\n"
            "Koneksia AI Soru Fabrikasi gunluk uretimini basariyla tamamladi!\n\n"
            f"- Calisma ID        : {run_id}\n"
            f"- Yeni Paket Surumu : v{new_version}\n"
            f"- Eklenen Soru      : +{added_count} adet\n"
            f"- Toplam Soru Havuzu: {total_pool_count} adet\n"
            f"- Gecen Sure        : {elapsed_seconds:.1f} sn\n"
            f"- Delta Paket URL   : {delta_url}\n"
        )
        return self.send(subject=subject, body=body)
