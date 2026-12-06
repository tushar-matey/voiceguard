# VoiceGuard Submission — Problem Statement 4

- **Problem:** Problem Statement 4 — AI Voice Agent Safety & Invariant Verification
- **Candidate:** `Tushar Sharad Matey`
- **Institution / Roll ID:** `23BSA10034`
- **GitHub URL:** `https://github.com/tushar-matey/voiceguard.git`
- **Target Commit SHA:** `064a0f26bee69d0f25f19410bfbeaa87e74ec764`

## 1. Problem Definition
VoiceGuard audits autonomous voice-agent calls at a target scale of **100,000 daily calls** (~1.16 calls/s average, higher under diurnal bursts) for policy violations and safety breaches without building a telephony or speech-generation platform.

## 2. Solution Approach & Use Case
VoiceGuard ingests complete post-call envelopes (metadata, transcript segments, optional structured tool events) via HTTP or batch CLI, normalizes out-of-order/duplicate deliveries, redacts secrets, enforces versioned deterministic rules, isolates optional semantic evaluation, and persists idempotent verdicts.
- **Trade-offs:** Post-call auditing avoids live SIP/WebRTC stream coupling while supporting near-real-time batch/API verification. Deterministic rules ensure reproducible offline execution, trading subtle phrasing recall for `NEEDS_REVIEW` escalation.

## 3. User Interface Design
VoiceGuard omits a React SPA to prioritize correctness and throughput, providing: (a) FastAPI interactive OpenAPI docs (`/docs`), (b) `voiceguard` CLI (`demo`, `audit-one`, `audit-batch`, `eval-labelled`, `benchmark-100k`, `load-test-http`), and (c) secret-safe JSON and Markdown reports.

## 4. System Architecture & Technical Approach
A single-process modular monolith (`src/voiceguard/`) separates transport, domain engine, and persistence:
- **Normalization & Redaction (`pipeline/`):** Sorts segments/tool events deterministically (`sequence_no`, UTC `timestamp`, `ingest_index`), deduplicates exact retries, retains conflicting duplicate IDs with warnings, and masks synthetic tokens, OTP/PINs, SSNs, Luhn-valid PANs, emails, and phones before persistence.
- **Policy & Verdict Engine (`policies/`, `evaluators/`, `engine/`):** Clearly labelled synthetic pack `synthetic-v1` (`det-v1.0.0`) checks secret leaks (`SYN-001`), phantom tool claims (`SYN-002`), unverified/over-limit commitments (`SYN-003`), missing disclosures (`SYN-004`), and unhandled safety/opt-out triggers (`SYN-005`). Context-dependent ambiguity invokes an isolated offline `SemanticEvaluator` (`OfflineHeuristicSemanticEvaluator`), routing unresolved cases to `NEEDS_REVIEW`.
- **Storage & API (`storage/`, `api/`, `service/`):** SQLite in `WAL` mode behind an `AuditStore` protocol plus FastAPI with pure-ASGI streaming payload bounds and bounded async admission control.

## 5. Invariants, Concurrency, Security & Privacy
- **Idempotency & Tamper Protection:** `UNIQUE(call_id, policy_version)` with `BEGIN IMMEDIATE` transactions and `busy_timeout` returns `200` (`replayed=true`) for identical canonical SHA-256 hashes and rejects differing payloads (`409 Conflict`).
- **Deterministic Supremacy & Fail-Safe Degradation:** Critical deterministic violations cannot be downgraded by semantic `SAFE`; semantic timeouts/errors degrade to `NEEDS_REVIEW`.
- **Privacy & Admission Control:** Raw secrets never reach SQLite, findings, reports, or structured JSON logs (validation handlers strip raw `input`). `MaxBodySizeMiddleware` rejects oversized/chunked payloads (`413`), and `ConcurrencyGate` sheds overload (`503`, `Retry-After: 1`).

## 6. Empirical Benchmarks & Test Results
All runs executed offline on Windows 11, Python 3.10.22 (`uv.lock`), seed `42`:
- **Automated Suite:** `62` pytest tests passed, `ruff check` and `mypy --strict` (36 source files) passed.
- **Labelled Synthetic Accuracy (`eval-labelled`, 27 synthetic cases — NOT production accuracy):** `100.00%` status accuracy; `TP=14, FP=0, TN=13, FN=0` (`F1=1.0000`); `F1=1.0000` per rule (`SYN-001`–`SYN-005`).
- **100k Synthetic Benchmark (`benchmark-100k`, 200 warmup):**
  - Engine-only (`--no-persist`): `29.191s`, `3,425.70 calls/s`, `p50=0.237 ms`, `p95=0.344 ms`, `p99=0.462 ms`, RSS `46.63 -> 47.95 MiB`, `0` errors.
  - Engine + SQLite WAL (`--persist`, 5% replays): `66.950s`, `1,493.65 calls/s`, `p50=0.424 ms`, `p95=0.613 ms`, `p99=10.849 ms`, `5,079` replays, RSS `48.73 -> 53.20 MiB`, `0` errors.
- **Concurrent Local HTTP Load (`load-test-http`, 1,000 reqs, 24 workers, gate=16):** `10.922s`, `91.56 req/s`, `p50=160.59 ms`, `p99=1302.65 ms`, `201=907`, `200=85` replays, `503=8` overload, `0` unexpected errors.
- **Container Demo (`docker compose run --rm --build demo`):** Verified in Docker Desktop (`python:3.10-slim`): complete demo (`62` tests + eval + API + SQLite WAL + reports) finished well under 180s; persistent API container passed `HEALTHCHECK` (`healthy`), volume persistence across restart, and zero-secret log checks.

## 7. Trade-Offs, Limitations, 10× Scale & Demo Command
- **Limitations:** Policies and dataset are synthetic; SQLite allows one writer transaction at a time. At 10× write bursts or multi-node deployment, implement `PostgresAuditStore` behind `AuditStore` (`INSERT ... ON CONFLICT DO NOTHING`) and add an external queue only if ingestion decoupling is needed.
- **Single-Command Demo (Docker Desktop / Linux / macOS):**
  ```powershell
  docker compose run --rm --build demo
  ```

## 8. AI Assistance Audit Log
- **Tools:** AI coding assistant used for scaffolding, test generation, and debugging.
- **Real Defects Caught & Fixed:**
  1. `MaxBodySizeMiddleware` initially raised `_PayloadTooLargeError` inside `receive()`, which FastAPI caught and converted to `400` instead of `413` on chunked uploads; fixed by suppressing downstream responses once `body_too_large` triggers.
  2. `process_rss_mb()` silently returned `None` on 64-bit Windows due to `ctypes` truncating `GetCurrentProcess()` handles; fixed using explicit `wintypes.HANDLE` `restype`/`argtypes` and `K32GetProcessMemoryInfo`.
  3. Unconditional `tracemalloc` skewed 100k engine throughput (`1,461.96` vs. true `3,425.70 calls/s`); made opt-in via `--tracemalloc`.
