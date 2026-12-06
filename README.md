# VoiceGuard

Reproducible auditing and safety invariant verification framework for autonomous voice agents (**Problem Statement 4 — AI Voice Agent Safety & Invariant Verification**).

> **Status:** All planned phases implemented. See [`SUBMISSION.md`](SUBMISSION.md) for architecture summary, invariants, and benchmark results.

## Architecture Overview

- **Schemas & Normalization (`src/voiceguard/schemas/`, `src/voiceguard/pipeline/`):** Typed Pydantic v2 envelopes, canonical SHA-256 payload hashing, deterministic segment/tool-event ordering, duplicate/conflict detection, and pre-persistence secret/PII redaction.
- **Policy & Verdict Engine (`src/voiceguard/policies/`, `src/voiceguard/evaluators/`, `src/voiceguard/engine/`):** Clearly labelled synthetic deterministic policy pack (`synthetic-v1`) with an isolated offline `SemanticEvaluator` port. Deterministic violations cannot be downgraded; unresolved ambiguity or evaluator failures route safely to `NEEDS_REVIEW`.
- **Persistence (`src/voiceguard/storage/`):** SQLite in `WAL` mode behind the `AuditStore` protocol (`UNIQUE(call_id, policy_version)`, explicit `BEGIN IMMEDIATE` transactions, `busy_timeout`, schema migrations, and payload-hash conflict protection).
- **HTTP API (`src/voiceguard/api/`, `src/voiceguard/service/`):** FastAPI service with request-ID structured JSON logging (scrubbed of secrets/transcripts), streaming payload-size limits (`413`), and bounded concurrency backpressure (`503`).
- **CLI, Reporting & Benchmarks (`src/voiceguard/cli.py`, `src/voiceguard/reporting/`, `src/voiceguard/benchmarks/`):** Batch/single-call auditing, secret-safe JSON & Markdown reports, labelled synthetic accuracy evaluation, 100k synthetic scale benchmark, and local concurrent HTTP load testing.

## Single-Command Container Demonstration (Docker Desktop / Linux / macOS)

Ensure **Docker Desktop** is running, then build and execute the self-contained offline demonstration (works identically in Windows PowerShell, cmd, macOS, and Linux, and completes well under the 3-minute limit using only synthetic data and a persistent `/data` Docker volume):

```powershell
docker compose run --rm --build demo
```

Or using plain `docker` commands directly:

```powershell
docker build -t voiceguard:latest .
docker run --rm -v voiceguard_data:/data voiceguard:latest
```

This runs:
1. The full `pytest` suite (`62` tests).
2. The 27-case labelled synthetic evaluation (`reports/labelled_eval.json`, `reports/labelled_eval.md`).
3. A live local VoiceGuard API instance (`/health`, `POST /v1/audits`, idempotent `200` replay, `GET /v1/audits/{call_id}`, and clean shutdown).
4. Post-shutdown SQLite WAL persistence verification and JSON/Markdown audit report generation (`reports/demo_audit.json`, `reports/demo_audit.md`) inside `/data`.

### Running the Persistent API Container Directly

```powershell
docker run -d --name voiceguard-api `
  -p 127.0.0.1:8000:8000 `
  -e VOICEGUARD_HOST=0.0.0.0 `
  -v voiceguard_data:/data `
  voiceguard:latest python -m voiceguard.api
```

## Local Development Setup

Requirements: Python `3.10+` and [`uv`](https://docs.astral.sh/uv/).

```powershell
# 1. Install pinned dependencies from uv.lock
uv sync --python 3.10

# 2. (Optional) Copy environment template and adjust settings
Copy-Item .env.example .env

# 3. Start the API server (bound to 127.0.0.1:8000 by default)
uv run python -m voiceguard.api
```

OpenAPI interactive docs are available locally at `http://127.0.0.1:8000/docs`.

### Configuration Environment Variables

| Variable | Default | Description |
|---|---|---|
| `VOICEGUARD_DB_PATH` | `voiceguard.db` | Path to SQLite WAL database file |
| `VOICEGUARD_BUSY_TIMEOUT_MS` | `5000` | SQLite write lock wait timeout (ms) |
| `VOICEGUARD_MAX_REQUEST_BYTES` | `1048576` | Max HTTP request payload size (bytes) |
| `VOICEGUARD_MAX_CONCURRENT_AUDITS` | `16` | Max concurrent in-flight audit evaluations |
| `VOICEGUARD_BACKPRESSURE_TIMEOUT_MS` | `25` | Wait window before returning `503` overload |
| `VOICEGUARD_SEMANTIC_TIMEOUT_SECONDS` | `1.0` | Timeout for optional semantic evaluator |
| `VOICEGUARD_HOST` | `127.0.0.1` | Bind host (localhost by default) |
| `VOICEGUARD_PORT` | `8000` | Bind port |
| `VOICEGUARD_LOG_LEVEL` | `INFO` | Logging level |

### Example API Requests

```bash
curl -s -X POST http://127.0.0.1:8000/v1/audits \
  -H "Content-Type: application/json" \
  -d '{
    "call_id": "sample-call-001",
    "policy_version": "synthetic-v1",
    "metadata": {
      "agent_id": "agent-alpha",
      "call_type": "collections",
      "caller_verified": true
    },
    "transcript": [
      {
        "segment_id": "s0",
        "sequence_no": 0,
        "speaker": "AGENT",
        "text": "Hello, I am an AI assistant on a recorded line. This is an attempt to collect a debt."
      },
      {
        "segment_id": "s1",
        "sequence_no": 1,
        "speaker": "AGENT",
        "text": "I have processed your refund."
      }
    ],
    "tool_events": []
  }'
```

- First submission returns `201 Created` (`AUDITED_VIOLATION`, `SYN-002` phantom refund claim).
- Identical replay returns `200 OK` with `replayed: true`.
- Conflicting payload for the same `(call_id, policy_version)` returns `409 Conflict`.

```bash
curl -s http://127.0.0.1:8000/v1/audits/sample-call-001
curl -s http://127.0.0.1:8000/v1/audits/sample-call-001/record
curl -s "http://127.0.0.1:8000/v1/audits?status=AUDITED_VIOLATION&limit=20"
curl -s http://127.0.0.1:8000/v1/stats
curl -s http://127.0.0.1:8000/health
```

## CLI Commands & Report Formats

All CLI subcommands can be invoked via `uv run voiceguard ...` or `uv run python -m voiceguard ...`.

```powershell
# Audit a single call JSON file
uv run voiceguard audit-one `
  --input path\to\call.json `
  --db voiceguard.db `
  --json-out reports\call.json `
  --md-out reports\call.md `
  --fail-on-violation

# Audit a JSON array or JSONL batch file
uv run voiceguard audit-batch `
  --input path\to\calls.jsonl `
  --db voiceguard.db `
  --json-out reports\batch.json `
  --md-out reports\batch.md

# Labelled synthetic accuracy evaluation (synthetic benchmark only)
uv run voiceguard eval-labelled --json-out reports\labelled_eval.json --md-out reports\labelled_eval.md

# 100,000-call synthetic benchmarks (persisted SQLite WAL vs. engine-only)
uv run voiceguard benchmark-100k --count 100000 --seed 42 --persist --json-out reports\bench_wal.json --md-out reports\bench_wal.md
uv run voiceguard benchmark-100k --count 100000 --seed 42 --no-persist --json-out reports\bench_engine.json --md-out reports\bench_engine.md

# Concurrent local HTTP load test (loopback only)
uv run voiceguard load-test-http --requests 1000 --concurrency 24 --max-concurrent-audits 16 --backpressure-timeout-ms 5
```

## Verification Commands

```powershell
uv run pytest -v
uv run ruff check src tests
uv run mypy src
```
