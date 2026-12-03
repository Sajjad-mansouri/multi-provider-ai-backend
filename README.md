# Multi-Provider AI Backend

A modular, production-oriented FastAPI backend for integrating multiple Large Language Model (LLM) providers.

## Technology Stack

- Python 3.12+
- FastAPI
- Pydantic v2
- Pydantic Settings
- HTTPX
- Pytest
- pytest-asyncio
- Ruff
- pre-commit
- uv

## Project Architecture

```text
src/multi_provider_ai_backend/
├── api/
│   ├── routes/
│   └── router.py
├── core/
│   ├── config.py
│   └── container.py
├── dependencies/
│   └── container.py
├── schemas/
│   └── health.py
├── lifespan.py
└── main.py
```

## Implemented Stages

### Stage 0 — Project Foundation

- [x] Repository initialization
- [x] src layout
- [x] Dependency management with uv
- [x] Initial architecture
- [x] Pytest configuration
- [x] Ruff configuration
- [x] pre-commit configuration

### Stage 1 — Application Foundation

- [x] Pydantic Settings
- [x] Environment configuration
- [x] Application Factory
- [x] FastAPI Lifespan
- [x] Application Container
- [x] Dependency Injection
- [x] Health Check Endpoint
- [x] Configuration tests
- [x] Application lifecycle tests

## Development Setup

### Requirements

- Python 3.12+
- uv

### Install Dependencies

```bash
uv sync --all-groups
```

### Configure Environment

```bash
cp .env.example .env
```

### Run Application

```bash
uv run uvicorn multi_provider_ai_backend.main:app --reload
```

### API Documentation

http://127.0.0.1:8000/docs

### Health Check

http://127.0.0.1:8000/health

### Run Tests

```bash
uv run pytest -v
```

### Run Lint

```bash
uv run ruff check .
```

### Check Formatting

```bash
uv run ruff format --check .
```

### Run Pre-commit

```bash
uv run pre-commit run --all-files
```

## Current API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | Application health check |

## License

To be determined.
