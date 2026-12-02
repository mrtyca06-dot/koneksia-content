"""Google Gemini REST API istemcisi (sifir harici paket, dahili timeout korumali)."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from typing import Any, Callable

from config import FactoryConfig


_RETRYABLE_HTTP_CODES = {429, 500, 502, 503, 504}
_FALLBACK_HTTP_CODES = {404, 429, 500, 502, 503, 504}
_EXCLUDED_DISCOVERY_KEYWORDS = (
    "embedding",
    "tts",
    "image",
    "audio",
    "vision",
    "live",
    "robotics",
    "computer-use",
)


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


class _FallbackCandidateError(Exception):
    def __init__(self, original: GeminiApiError) -> None:
        super().__init__(str(original))
        self.original = original


class GeminiQuestionClient:
    def __init__(
        self,
        config: FactoryConfig,
        *,
        opener: Callable[..., Any] | None = None,
        sleep_fn: Callable[[float], None] | None = None,
    ) -> None:
        self._config = config
        self._opener = opener or urllib.request.urlopen
        self._sleep = sleep_fn or time.sleep
        self._active_model: str = config.gemini_model
        self._discovered_models: list[str] | None = None

    @property
    def active_model(self) -> str:
        return self._active_model

    def generate_batch(
        self,
        *,
        mode: str,
        difficulty: str,
        sub_theme: str,
        count: int,
        recent_examples: list[str],
        viral_topic: str | None = None,
    ) -> list[dict[str, Any]]:
        if not self._config.gemini_api_key:
            raise GeminiApiError("GEMINI_API_KEY ortam degiskeni tanimli degil.")

        prompt = self._build_prompt(
            mode=mode,
            difficulty=difficulty,
            sub_theme=sub_theme,
            count=count,
            recent_examples=recent_examples,
            viral_topic=viral_topic,
        )
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.95,
                "responseMimeType": "application/json",
            },
        }
        body = json.dumps(payload).encode("utf-8")

        candidates = self._candidate_models()
        tried: set[str] = set()
        last_err: Exception | None = None

        def _try_models(model_list: list[str]) -> list[dict[str, Any]] | None:
            nonlocal last_err
            for model_name in model_list:
                if model_name in tried:
                    continue
                tried.add(model_name)
                try:
                    result = self._call_single_model(model_name, body)
                    if model_name != self._active_model:
                        print(f"[Gemini] Yedek modele gecildi ve basarili oldu: {model_name}", flush=True)
                    self._active_model = model_name
                    return result
                except _FallbackCandidateError as exc:
                    last_err = exc.original
                    print(
                        f"[Gemini] Model '{model_name}' basarisiz ({exc.original}). "
                        "Sonraki yedek model deneniyor...",
                        flush=True,
                    )
                    continue
            return None

        result = _try_models(candidates)
        if result is not None:
            return result

        # Tum tanimli modeller 404/429/503 verdiyse API'deki aktif Flash modellerini otomatik kesfet.
        discovered = self._discover_flash_models(exclude=tried)
        if discovered:
            print(f"[Gemini] Otomatik kesfedilen yedek modeller deneniyor: {', '.join(discovered)}", flush=True)
            result = _try_models(discovered)
            if result is not None:
                return result

        raise last_err or GeminiApiError("Tum Gemini modelleri basarisiz oldu.")

    def _candidate_models(self) -> list[str]:
        ordered = [self._active_model, self._config.gemini_model, *self._config.gemini_fallback_models]
        result: list[str] = []
        for m in ordered:
            cleaned = m.strip()
            if cleaned.startswith("models/"):
                cleaned = cleaned[len("models/") :]
            if cleaned and cleaned not in result:
                result.append(cleaned)
        return result

    def _call_single_model(self, model_name: str, body: bytes) -> list[dict[str, Any]]:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model_name}:generateContent?key={self._config.gemini_api_key}"
        )
        last_err: GeminiApiError | None = None
        for attempt in range(1, 3):
            req = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with self._opener(
                    req,
                    timeout=self._config.api_timeout_seconds,
                ) as resp:
                    raw = resp.read().decode("utf-8")
                return self._parse_response(raw)
            except urllib.error.HTTPError as exc:
                err_body = exc.read().decode("utf-8", errors="ignore")[:300]
                last_err = GeminiApiError(f"[{model_name}] HTTP {exc.code}: {err_body}")
                if exc.code in _RETRYABLE_HTTP_CODES and attempt == 1:
                    self._sleep(2)
                    continue
                if exc.code in _FALLBACK_HTTP_CODES:
                    raise _FallbackCandidateError(last_err) from exc
                raise last_err from exc
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_err = GeminiApiError(f"[{model_name}] Ag/Timeout hatasi: {exc}")
                if attempt == 1:
                    self._sleep(2)
                    continue
                raise _FallbackCandidateError(last_err) from exc

        raise _FallbackCandidateError(last_err or GeminiApiError(f"[{model_name}] Bilinmeyen hata."))

    def _discover_flash_models(self, *, exclude: set[str]) -> list[str]:
        if self._discovered_models is None:
            self._discovered_models = self._fetch_available_flash_models()
        return [m for m in self._discovered_models if m not in exclude][:3]

    def _fetch_available_flash_models(self) -> list[str]:
        url = f"https://generativelanguage.googleapis.com/v1beta/models?key={self._config.gemini_api_key}"
        req = urllib.request.Request(url, method="GET")
        try:
            with self._opener(req, timeout=min(20, self._config.api_timeout_seconds)) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            print(f"[Gemini] Model kesfi basarisiz: {exc}", flush=True)
            return []

        found: list[str] = []
        for item in data.get("models") or []:
            if not isinstance(item, dict):
                continue
            methods = item.get("supportedGenerationMethods") or []
            if "generateContent" not in methods:
                continue
            raw_name = str(item.get("name") or "")
            short_name = raw_name[len("models/") :] if raw_name.startswith("models/") else raw_name
            lower = short_name.lower()
            if "gemini" not in lower or "flash" not in lower:
                continue
            if any(bad in lower for bad in _EXCLUDED_DISCOVERY_KEYWORDS):
                continue
            found.append(short_name)

        # Lite ve yeni surumlere oncelik ver (yogunlukta genelde en kararli olanlar).
        found.sort(key=lambda name: ("lite" not in name.lower(), name), reverse=False)
        return found

    def _build_prompt(
        self,
        *,
        mode: str,
        difficulty: str,
        sub_theme: str,
        count: int,
        recent_examples: list[str],
        viral_topic: str | None = None,
    ) -> str:
        examples_block = "\n".join(f"- {ex}" for ex in recent_examples[:8])
        viral_block = ""
        if viral_topic and viral_topic.strip():
            viral_block = f"""
- GUNCEL ENDONEZYA VIRAL GUNDEM TEMASI: "{viral_topic.strip()}"
- Esprili & Sarkastik Ton Kurallari (COK ONEMLI):
  1. Sorulari bu guncel Endonezya viral konusundan ilham alarak, zeki, esprili ve hafif sarkastik (sindiran halus / humor sarkas tipis ala netizen Indonesia) bir dille yaz; okuyanlari guldursun ve hemen sohbet baslatsin.
  2. Konuyu gunluk iliski/arkadaslik/hayat senaryolarina bagla (orn. "Kalau pasanganmu/temanmu..." veya "Menurut kamu...").
  3. Asla hakaret, iftira, nefret soylemi, parti kavgasi veya trajediyle dalga gecme OLMASIN — %100 Google Play uyumlu, zeki ve sicak mizah olsun.
"""
        return f"""
Sen Endonezya'da cok populer olan "Koneksia" adli sosyal sohbet kart oyunu icin soru yazarisin.
Asagidaki kurallara %100 uyarak TAM OLARAK {count} adet YEPYENI ve OZGUN kart sorusu uret:

- Mod: {_MODE_DESCRIPTIONS.get(mode, mode)}
- Zorluk: {_DIFFICULTY_DESCRIPTIONS.get(difficulty, difficulty)}
- Bugunun Alt Temasi: {sub_theme}
{viral_block}- Dil Kurallari:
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
