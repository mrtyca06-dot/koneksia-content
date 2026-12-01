"""Google Gemini REST API istemcisi (sifir harici paket, dahili timeout korumali)."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any

from config import FactoryConfig


_MODE_DESCRIPTIONS: dict[str, str] = {
    "nongkrong": "Arkadas grubu sohbeti (Nongkrong — eglenceli, samimi, 2-4 kisi)",
    "pdkt": "Yeni flort / tanisma donemi (PDKT — merak uyandiran, tatli, 2 kisi)",
    "menuju_halal": "Evlilik yolundaki ciftler (Menuju Halal — gelecek, degerler, sicak ve ciddi)",
    "rumah_tangga": "Evli ciftler (Rumah Tangga — derin bag, gunluk hayat, empati)",
    "gossip_cewek": "Kiz kiza dertlesme (Gossip Cewek / Bestie — samimi, eglenceli, icten)",
}

_DIFFICULTY_DESCRIPTIONS: dict[str, str] = {
    "chill": "Seviye 1 (Santai Aja): Rahat, eglenceli, buz kirici, hafif sorular.",
    "warm": "Seviye 2 (Boleh Nih): Biraz daha kisisel, merak uyandirici, samimi sorular.",
    "spicy": "Seviye 3 (Mulai Panas): Derin, durustluk gerektiren, heyecanli sorular (asla pornografik/kufurlu degil).",
    "dare": "Seviye 4 (Berani Nggak?): Cesaret veya cok cesur itiraf karti (guvenli, Google Play 17+ uyumlu, saygili).",
}


class GeminiApiError(RuntimeError):
    """Gemini API cagrisi basarisiz oldugunda firlatilir."""


class GeminiQuestionClient:
    def __init__(self, config: FactoryConfig) -> None:
        self._config = config

    def generate_batch(
        self,
        *,
        mode: str,
        difficulty: str,
        sub_theme: str,
        count: int,
        recent_examples: list[str],
    ) -> list[dict[str, Any]]:
        if not self._config.gemini_api_key:
            raise GeminiApiError("GEMINI_API_KEY ortam degiskeni tanimli degil.")

        prompt = self._build_prompt(
            mode=mode,
            difficulty=difficulty,
            sub_theme=sub_theme,
            count=count,
            recent_examples=recent_examples,
        )

        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self._config.gemini_model}:generateContent?key={self._config.gemini_api_key}"
        )
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.95,
                "responseMimeType": "application/json",
            },
        }
        body = json.dumps(payload).encode("utf-8")

        last_err: Exception | None = None
        for attempt in range(1, 3):
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(
                    req,
                    timeout=self._config.api_timeout_seconds,
                ) as resp:
                    raw = resp.read().decode("utf-8")
                return self._parse_response(raw)
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="ignore")[:300]
                last_err = GeminiApiError(f"HTTP {exc.code}: {err_body}")
                if exc.code in {429, 500, 503} and attempt == 1:
                    time.sleep(3)
                    continue
                raise last_err from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_err = GeminiApiError(f"Ag/Timeout hatasi: {exc}")
                if attempt == 1:
                    time.sleep(2)
                    continue
                raise last_err from exc

        raise last_err or GeminiApiError("Bilinmeyen Gemini API hatasi.")

    def _build_prompt(
        self,
        *,
        mode: str,
        difficulty: str,
        sub_theme: str,
        count: int,
        recent_examples: list[str],
    ) -> str:
        examples_block = "\n".join(f"- {ex}" for ex in recent_examples[:8])
        return f"""
Sen Endonezya'da cok populer olan "Koneksia" adli sosyal sohbet kart oyunu icin soru yazarisin.
Asagidaki kurallara %100 uyarak TAM OLARAK {count} adet YEPYENI ve OZGUN kart sorusu uret:

- Mod: {_MODE_DESCRIPTIONS.get(mode, mode)}
- Zorluk: {_DIFFICULTY_DESCRIPTIONS.get(difficulty, difficulty)}
- Bugunun Alt Temasi: {sub_theme}
- Dil Kurallari:
  1. `template_text`: Dogal Endonezya konusma dili (Bahasa Indonesia santai/gaul — aku/kamu veya lo/gue dengeli, kesinlikle robotik ceviri gibi durmayan, akici).
  2. `template_text_tr`: Ayni sorunun dogal Turkce karsiligi.
  3. `regional_tag`: "umum" veya uygun ise "jaksel".
- Guvenlik Kurallari: Kufur, cinsellik/NSFW, nefret soylemi, siyasi kavga, intihar veya URL/link KESINLIKLE yasaktir.
- Asagidaki mevcut sorularla benzerlik KURMA:
{examples_block or "- (yok)"}

SADECE asagidaki JSON dizisi formatinda yanit ver (baska hicbir aciklama yazma):
[
  {{
    "template_text": "Endonezyaca soru...",
    "template_text_tr": "Turkce soru...",
    "regional_tag": "umum"
  }}
]
""".strip()

    @staticmethod
    def _parse_response(raw_json: str) -> list[dict[str, Any]]:
        data = json.loads(raw_json)
        candidates = data.get("candidates") or []
        if not candidates:
            raise GeminiApiError("Gemini yanitinda aday (candidates) bos dondu.")
        parts = candidates[0].get("content", {}).get("parts") or []
        if not parts:
            raise GeminiApiError("Gemini yanitinda metin parcasi yok.")
        text = str(parts[0].get("text", "")).strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text.lower().startswith("json"):
                text = text[4:].strip()
        parsed = json.loads(text)
        if not isinstance(parsed, list):
            raise GeminiApiError("Gemini JSON dizisi dondurmedi.")
        return [item for item in parsed if isinstance(item, dict)]
