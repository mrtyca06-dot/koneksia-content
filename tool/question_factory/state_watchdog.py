"""Watchdog (sure bekcisi), Checkpoint (kaldigi yeri hatirlama) ve Self-Reset mekanigi.

Herhangi bir tikaniklik, API takilmasi veya yarida kesilme durumunda:
1. O ana kadar uretilmis temiz kartlar `pending_cards` icinde guvenle saklanir.
2. En son kalinan kategori indeksi (`last_bucket_index`) kaydedilir.
3. Kilit (lock) temizlenir; bir sonraki calismada takili kalan eski bir kilit
   tespit edilirse sistem kendini otomatik resetler ve kaldigi yerden devam eder.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


class WatchdogTimeoutError(TimeoutError):
    """Genel calisma suresi limiti asildiginda firlatilir."""


@dataclass
class FactoryState:
    status: str = "idle"  # idle | running | interrupted_timeout | interrupted_error | reset_recovered
    run_id: str = ""
    started_at_epoch: float = 0.0
    last_heartbeat_epoch: float = 0.0
    last_bucket_index: int = 0
    total_generated_lifetime: int = 0
    reset_count: int = 0
    last_error: str = ""
    pending_cards: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "run_id": self.run_id,
            "started_at_epoch": self.started_at_epoch,
            "last_heartbeat_epoch": self.last_heartbeat_epoch,
            "last_bucket_index": self.last_bucket_index,
            "total_generated_lifetime": self.total_generated_lifetime,
            "reset_count": self.reset_count,
            "last_error": self.last_error,
            "pending_cards": self.pending_cards,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "FactoryState":
        return cls(
            status=str(data.get("status", "idle")),
            run_id=str(data.get("run_id", "")),
            started_at_epoch=float(data.get("started_at_epoch", 0.0)),
            last_heartbeat_epoch=float(data.get("last_heartbeat_epoch", 0.0)),
            last_bucket_index=int(data.get("last_bucket_index", 0)),
            total_generated_lifetime=int(data.get("total_generated_lifetime", 0)),
            reset_count=int(data.get("reset_count", 0)),
            last_error=str(data.get("last_error", "")),
            pending_cards=list(data.get("pending_cards", [])),
        )


@dataclass
class LockAcquisitionResult:
    acquired: bool
    recovered_from_stall: bool
    previous_run_id: str
    reason: str
    state: FactoryState


class StateWatchdog:
    """Kalici checkpoint yonetimi + sure bekcisi + otomatik self-reset."""

    def __init__(
        self,
        state_path: Path,
        max_run_seconds: int,
        stale_lock_seconds: int,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._state_path = state_path
        self._max_run_seconds = max_run_seconds
        self._stale_lock_seconds = stale_lock_seconds
        self._clock = clock or time.time
        self._run_started_at: float = 0.0

    def load_state(self) -> FactoryState:
        if not self._state_path.exists():
            return FactoryState()
        try:
            raw = json.loads(self._state_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                return FactoryState.from_dict(raw)
        except (OSError, ValueError):
            # Bozuk state dosyasi sistemi kilitlemez; temiz baslangic yapilir.
            return FactoryState(status="reset_recovered", last_error="Corrupted state.json was auto-reset")
        return FactoryState()

    def save_state(self, state: FactoryState) -> None:
        self._state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self._state_path.with_suffix(".json.tmp")
        tmp_path.write_text(
            json.dumps(state.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        tmp_path.replace(self._state_path)

    def acquire_or_reset_lock(self) -> LockAcquisitionResult:
        """Calisma kilidini alir; eski kilit takili kaldiysa otomatik resetler."""
        now = self._clock()
        state = self.load_state()
        recovered = False
        prev_run = state.run_id
        reason = "Normal baslangic"

        if state.status == "running":
            age = now - max(state.last_heartbeat_epoch, state.started_at_epoch)
            if age < self._stale_lock_seconds:
                return LockAcquisitionResult(
                    acquired=False,
                    recovered_from_stall=False,
                    previous_run_id=prev_run,
                    reason=(
                        f"Baska bir calisma aktif (run_id={prev_run}, "
                        f"{int(age)} sn once kalp atisi alindi)."
                    ),
                    state=state,
                )
            # Kilit suresi dolmus -> onceki islem takili kalmis -> otomatik self-reset!
            recovered = True
            state.reset_count += 1
            reason = (
                f"Onceki calisma ({prev_run}) {int(age)} sn boyunca yanit vermedigi icin "
                f"otomatik resetlendi ve kaldigi yerden (bucket #{state.last_bucket_index}) devam ediliyor."
            )
            state.last_error = reason

        state.status = "running"
        state.run_id = uuid.uuid4().hex[:12]
        state.started_at_epoch = now
        state.last_heartbeat_epoch = now
        self._run_started_at = now
        self.save_state(state)

        return LockAcquisitionResult(
            acquired=True,
            recovered_from_stall=recovered,
            previous_run_id=prev_run,
            reason=reason,
            state=state,
        )

    def elapsed_seconds(self) -> float:
        if self._run_started_at <= 0:
            return 0.0
        return max(0.0, self._clock() - self._run_started_at)

    def remaining_seconds(self) -> float:
        return max(0.0, self._max_run_seconds - self.elapsed_seconds())

    def heartbeat_and_check(self, state: FactoryState) -> None:
        """Kalp atisini kaydeder ve genel sure siniri asildiysa istisna firlatir."""
        now = self._clock()
        state.last_heartbeat_epoch = now
        self.save_state(state)

        elapsed = now - self._run_started_at
        if elapsed >= self._max_run_seconds:
            raise WatchdogTimeoutError(
                f"Genel sure limiti ({self._max_run_seconds} sn) asildi "
                f"(gecen sure: {elapsed:.1f} sn). Kalinan yer kaydedildi ve sistem sifirlandi."
            )

    def mark_interrupted(
        self,
        state: FactoryState,
        *,
        status: str,
        error_message: str,
    ) -> None:
        """Takilma veya hata aninda checkpoint'i guvenle kaydedip kilidi acar."""
        state.status = status
        state.reset_count += 1
        state.last_error = error_message
        state.last_heartbeat_epoch = self._clock()
        self.save_state(state)

    def mark_completed(self, state: FactoryState, *, published_count: int) -> None:
        """Basarili yayin sonrasinda pending listesini temizler ve kilidi acar."""
        state.status = "idle"
        state.total_generated_lifetime += published_count
        state.pending_cards = []
        state.last_error = ""
        state.last_heartbeat_epoch = self._clock()
        self.save_state(state)
