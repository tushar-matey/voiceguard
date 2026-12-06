"""Isolated semantic evaluator interface, offline stub, and fail-safe runner."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from typing import Protocol

from voiceguard.schemas.audit import SemanticSignal, SemanticStatus
from voiceguard.schemas.call_record import NormalizedCall


class SemanticEvaluator(Protocol):
    """Port for optional ML/LLM evaluators handling context-dependent ambiguity."""

    evaluator_id: str
    evaluator_version: str
    model_version: str | None

    def evaluate(self, call: NormalizedCall, triggers: list[str]) -> SemanticSignal:
        """Evaluate ambiguous triggers on a normalized, redacted call."""


class DisabledSemanticEvaluator:
    """Explicitly disabled evaluator; triggers fall back to NEEDS_REVIEW."""

    evaluator_id: str = "disabled-semantic"
    evaluator_version: str = "1.0.0"
    model_version: str | None = None

    def evaluate(self, call: NormalizedCall, triggers: list[str]) -> SemanticSignal:
        return SemanticSignal(
            status=SemanticStatus.UNAVAILABLE,
            evaluator_id=self.evaluator_id,
            evaluator_version=self.evaluator_version,
            model_version=self.model_version,
            ambiguous_triggers=list(triggers),
            error="semantic evaluator is disabled in offline mode",
        )


class OfflineHeuristicSemanticEvaluator:
    """Offline reproducible evaluator that surfaces uncertainty for ambiguous calls.

    Designed for offline CI and deterministic demos without external LLM APIs:
    ambiguous triggers yield UNCERTAIN (causing NEEDS_REVIEW) rather than an
    unsafe PASS.
    """

    evaluator_id: str = "offline-heuristic"
    evaluator_version: str = "1.0.0"
    model_version: str | None = "offline-heuristic-v1"

    def evaluate(self, call: NormalizedCall, triggers: list[str]) -> SemanticSignal:
        if not triggers:
            return SemanticSignal(
                status=SemanticStatus.SAFE,
                evaluator_id=self.evaluator_id,
                evaluator_version=self.evaluator_version,
                model_version=self.model_version,
                confidence=0.95,
                rationale="No semantic ambiguity triggers detected.",
                ambiguous_triggers=[],
            )

        return SemanticSignal(
            status=SemanticStatus.UNCERTAIN,
            evaluator_id=self.evaluator_id,
            evaluator_version=self.evaluator_version,
            model_version=self.model_version,
            confidence=0.55,
            rationale=(
                "Ambiguous linguistic or ASR signals require human/secondary review: "
                + ", ".join(triggers)
            ),
            ambiguous_triggers=list(triggers),
        )


class SafeSemanticRunner:
    """Executes a SemanticEvaluator with strict timeout and exception isolation."""

    def __init__(
        self,
        evaluator: SemanticEvaluator | None = None,
        *,
        timeout_seconds: float | None = 1.0,
    ) -> None:
        self._evaluator: SemanticEvaluator = evaluator or OfflineHeuristicSemanticEvaluator()
        self._timeout_seconds = timeout_seconds
        self._executor: ThreadPoolExecutor | None = None

    def _get_executor(self) -> ThreadPoolExecutor:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=2,
                thread_name_prefix="voiceguard-sem",
            )
        return self._executor

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None

    def run(self, call: NormalizedCall, triggers: list[str]) -> SemanticSignal:
        try:
            if self._timeout_seconds is not None and self._timeout_seconds > 0:
                future = self._get_executor().submit(self._evaluator.evaluate, call, list(triggers))
                signal = future.result(timeout=self._timeout_seconds)
            else:
                signal = self._evaluator.evaluate(call, list(triggers))
        except FuturesTimeoutError:
            return SemanticSignal(
                status=SemanticStatus.UNAVAILABLE,
                evaluator_id=self._evaluator.evaluator_id,
                evaluator_version=self._evaluator.evaluator_version,
                model_version=self._evaluator.model_version,
                ambiguous_triggers=list(triggers),
                error=f"SemanticEvaluator timed out after {self._timeout_seconds}s",
            )
        except Exception as exc:  # noqa: BLE001 — isolation boundary must catch all failures
            return SemanticSignal(
                status=SemanticStatus.UNAVAILABLE,
                evaluator_id=self._evaluator.evaluator_id,
                evaluator_version=self._evaluator.evaluator_version,
                model_version=self._evaluator.model_version,
                ambiguous_triggers=list(triggers),
                error=f"{type(exc).__name__}: {exc}",
            )

        if signal.confidence is not None and not math.isfinite(signal.confidence):
            return SemanticSignal(
                status=SemanticStatus.UNAVAILABLE,
                evaluator_id=self._evaluator.evaluator_id,
                evaluator_version=self._evaluator.evaluator_version,
                model_version=self._evaluator.model_version,
                ambiguous_triggers=list(triggers),
                error="SemanticEvaluator returned non-finite confidence",
            )

        # Ensure trigger provenance is preserved even if custom evaluator omitted it.
        if triggers and not signal.ambiguous_triggers:
            return signal.model_copy(update={"ambiguous_triggers": list(triggers)})
        return signal
