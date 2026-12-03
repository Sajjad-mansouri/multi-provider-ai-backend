## Implemented Features

### Stage 0 — Project Initialization
- Python 3.12+ with `uv`
- `src/` package layout
- FastAPI project structure
- Pytest configuration
- Ruff linting and formatting
- Pre-commit hooks

### Stage 1 — Application Foundation
- FastAPI application factory
- Pydantic Settings configuration
- Environment variable support
- Application lifespan management
- Application container
- Health check endpoint
- Dependency injection using `Annotated`

### Stage 2 — Observability and Error Handling
- JSON structured logging
- Request ID generation
- Request ID response header
- HTTP request logging
- Request processing-time header
- Centralized application exception handling
- Standardized HTTP error responses
- Request validation error handling
- Safe handling of unexpected exceptions
- Unit and API tests

## Development Commands

```bash
uv sync --all-groups
uv run pytest -v
uv run ruff check .
uv run ruff format --check .
uv run pre-commit run --all-files
```

## Run the Application

```bash
uv run uvicorn multi_provider_ai_backend.main:app --reload
```

Health endpoint:

```text
GET /health
```