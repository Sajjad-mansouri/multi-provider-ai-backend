# Multi-Provider AI Backend

A modular, production-oriented FastAPI backend starter for integrating multiple Large Language Model (LLM) providers.

## Project Goals

- Support multiple LLM providers through a common architecture.
- Keep business logic independent of provider implementations.
- Provide asynchronous API communication.
- Implement reliable error handling and resilience.
- Support streaming AI responses.
- Track token usage and estimated costs when provider data is available.
- Maintain testable and maintainable application architecture.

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
- Docker
- GitHub Actions

## Current Implementation Status

### Stage 0 — Project Foundation

- [x] Repository initialization
- [x] src layout
- [x] Dependency management with uv
- [x] Initial project architecture
- [x] Pytest configuration
- [x] Ruff configuration
- [x] pre-commit configuration
- [x] Initial project structure test

## Development Setup

### Requirements

- Python 3.12+
- uv

### Installation

```bash
uv sync --all-groups
```

### Run Tests

```bash
uv run pytest
```

### Run Lint

```bash
uv run ruff check .
```

### Check Formatting

```bash
uv run ruff format --check .
```

### Run All Pre-commit Hooks

```bash
uv run pre-commit run --all-files
```

## Project Architecture

The project follows a modular src layout with separate packages for API, core configuration, providers, services, resilience, observability, database access, and repositories.

Additional functionality will be implemented incrementally throughout the development stages.

## License

To be determined.
