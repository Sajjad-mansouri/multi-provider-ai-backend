# Multi-Provider AI Backend Starter

A modular, provider-independent FastAPI backend designed to provide a production-oriented foundation for AI-powered applications.

The project currently supports Gemini and Coarena through separate provider adapters. Coarena exposes an OpenAI-compatible API; this project does not use the official OpenAI API directly.

The architecture focuses on separation of concerns, dependency injection, provider independence, reliability, observability, database integration, and testability.

## Tech Stack

- Python 3.11+
- FastAPI
- Pydantic v2
- Pydantic Settings
- HTTPX
- SQLAlchemy 2.x
- PostgreSQL
- asyncpg
- Alembic
- Pytest
- pytest-asyncio
- Ruff
- pre-commit
- uv
- Docker
- Docker Compose
- Prometheus Client
- OpenTelemetry

## Implemented Features

### Stage 0 — Project Initialization

- Python project initialization with `uv`
- `src/` package layout
- Modular project directory structure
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

### Stage 3 — LLM Provider Architecture

- Common `BaseLLMProvider` interface
- Provider registry
- Provider factory
- Provider selection through application settings
- Gemini provider adapter
- Coarena provider adapter using its OpenAI-compatible Chat Completions API
- Environment-based provider configuration
- Secret handling with Pydantic `SecretStr`
- Shared asynchronous HTTP client
- Provider dependency injection
- Provider-independent request and response models
- Mock-based provider tests without real API calls

### Stage 4 — Chat Service & API

- Provider-independent ChatService
- Chat API request and response schemas
- HTTP request validation
- Provider selection through chat requests
- Default provider selection through application settings
- Chat service dependency injection
- `POST /chat/completions` endpoint
- Conversion between API schemas and provider models
- Unit tests for ChatService
- API tests using dependency overrides

### Stage 5 — Prompt Engineering & Management

- PromptTemplate model
- Named and versioned prompt templates
- Default chat system prompt
- PromptBuilder for message preparation
- Automatic system instruction injection
- Preservation of existing system and developer messages
- PromptBuilder integration with ChatService
- Prompt dependency injection
- Unit tests for prompt templates and builder
- ChatService tests with prompt integration

### Stage 6 — Provider Reliability & Resilience

#### Provider Error Classification

- Unified provider error classification
- Provider HTTP status preservation
- Retryable and non-retryable error identification
- Network and timeout error classification
- Gemini and Coarena adapter error handling

#### Retry Policy & Mechanism

- Configurable retry policy
- Maximum retry attempts
- Exponential backoff
- Maximum retry delay
- Retry-After header support
- Async RetryExecutor
- Retry integration with ChatService
- Injectable sleep function for deterministic tests
- Unit tests for retry policies and execution

#### Timeout Management

- Configurable provider connection timeout
- Configurable provider read timeout
- Configurable provider write timeout
- Configurable connection pool timeout
- Centralized TimeoutPolicy
- HTTPX timeout integration
- Environment-based timeout configuration
- Timeout policy validation
- Unit tests for timeout configuration

#### Circuit Breaker

- CLOSED, OPEN, and HALF_OPEN states
- Configurable consecutive failure threshold
- Configurable recovery timeout
- Single half-open probe protection
- Async-safe state transitions with `asyncio.Lock`
- Independent circuit breakers per provider
- CircuitBreakerRegistry
- Dedicated circuit-open application exception
- Circuit breaker integration with RetryExecutor
- Fake clock-based unit tests
- Provider isolation tests

#### Provider Fallback

- Automatic fallback between Gemini and Coarena
- Retryable provider failure detection
- Circuit-breaker-aware fallback
- Explicit provider selection preservation
- Configurable fallback enablement
- Independent retry and circuit breaker execution per provider
- Unit tests for fallback behavior

#### Resilience Integration

- Integrated Retry, Circuit Breaker, and Provider Fallback
- Retry exhaustion handling
- Circuit-breaker-aware fallback
- Independent provider resilience execution
- Explicit provider selection preservation
- Integration tests for complete resilience flows

### Stage 7 — Structured Outputs & Response Validation

- Provider-independent response format schema
- Structured output request configuration
- JSON response format support
- Provider-specific structured output payload construction
- Gemini structured output configuration
- Coarena structured output configuration
- JSON response parsing
- JSON object validation
- Dedicated structured output parsing exception
- Dedicated structured output validation exception
- Structured output API endpoint
- Preservation of normal text chat behavior
- Unit and API tests for structured output handling

### Stage 8 — Streaming Responses

#### Provider Streaming Contract

- Provider-independent streaming interface
- `ChatCompletionStreamChunk` model
- Asynchronous streaming contract
- Compatibility with existing non-streaming provider implementations

#### Streaming Provider Adapters

- Gemini streaming support
- Coarena streaming support through its OpenAI-compatible API
- HTTPX asynchronous streaming requests
- Server-Sent Events (SSE) parsing
- Provider-specific streaming response extraction
- Streaming error classification
- Handling of malformed streaming events
- Unit tests for both provider adapters

#### Streaming Service & Dependency Injection

- Provider-independent StreamingService
- PromptBuilder integration
- Provider selection through request or application settings
- Streaming service dependency injection
- Lazy asynchronous stream consumption
- Provider stream lifecycle management

#### Streaming API

- `POST /chat/completions/stream` endpoint
- Server-Sent Events response format
- Incremental chunk delivery
- `chunk`, `done`, and `error` SSE events
- JSON serialization of streaming events
- Standardized streaming error responses
- API tests for successful and failed streaming responses

#### Streaming Lifecycle Management

- Explicit asynchronous stream cleanup
- Provider stream closure
- Service stream closure
- Generator lifecycle tests
- Client disconnect cleanup handling

#### Verification

- Ruff lint checks
- Ruff formatting checks
- Full test suite verification

### Stage 9 — Token Usage & Cost Tracking

#### Provider-Independent Usage Models

- Provider-independent `TokenUsage` model
- Input, output, and total token counts
- Optional cached input token count
- Optional usage metadata in chat responses

#### Provider Usage Extraction

- Gemini usage metadata extraction
- Coarena Chat Completions usage extraction
- Cached input token extraction when available
- Graceful handling of missing or malformed usage metadata
- Provider adapters preserve valid generated content when usage metadata is unavailable

#### Chat Service Integration

- Token usage propagation through ChatService
- Usage information in normal chat responses
- Usage information in structured output responses
- Optional estimated cost in API response schemas
- Omission of unavailable usage and cost fields from JSON responses

#### Model Pricing Configuration

- Provider-specific model pricing configuration
- Input token pricing
- Output token pricing
- Optional cached input token pricing
- Environment-based pricing configuration
- Decimal-based pricing values
- No hardcoded model prices
- Pricing registry keyed by provider and model
- Pricing remains optional

#### Cost Calculation

- Provider-independent CostCalculator
- Input and output token cost calculation
- Cached input token cost calculation when pricing is configured
- Decimal arithmetic for monetary calculations
- Graceful handling of missing pricing information
- Validation of usage data before cost calculation
- Optional estimated cost in normal and structured chat responses

#### Streaming Usage & Cost

- Provider-independent streaming usage event
- Gemini streaming usage extraction
- Coarena streaming usage extraction
- StreamingService usage event integration
- Estimated cost calculation for streaming usage
- Dedicated streaming usage output schema
- SSE usage event delivery
- Stream lifecycle preservation and cleanup

#### Verification

- Unit tests for usage models and extraction
- Unit tests for pricing and cost calculation
- ChatService integration tests
- Streaming usage and cost tests
- Dependency injection tests
- API response integration tests
- Full test suite verification
- Ruff lint and formatting checks

### Stage 10 — Observability & Monitoring

#### Observability Architecture

- Application-level `MetricsCollector` and `TracingManager`
- Independent Prometheus `CollectorRegistry` for each application instance
- Application container manages shared observability dependencies
- Provider instrumentation is integrated through provider decorators
- Chat services receive tracing and metrics dependencies through dependency injection

#### HTTP Metrics

- Total HTTP requests by method, route, and status code
- HTTP request duration histogram
- Metrics middleware records requests, including failed requests
- Non-HTTP ASGI scopes are ignored

#### LLM and Provider Metrics

- Total provider requests by provider, model, and status
- Provider request duration
- Total input and output tokens
- Estimated LLM cost in USD
- LLM errors classified by error type
- Streaming request outcomes: success, error, and early close
- Streaming duration and content chunk counts
- Early stream closure tracking

#### Distributed Tracing

- OpenTelemetry SDK integration
- Independent `TracerProvider` per application instance
- Configurable service name through `APP_TRACING_SERVICE_NAME`
- FastAPI server request instrumentation
- Provider-level spans and exception recording
- Trace context propagation across HTTP, chat services, and providers
- Streaming trace lifecycle and error tracking
- Explicit trace flushing and shutdown during application cleanup

#### Metrics Endpoint

- `GET /metrics` exposes Prometheus-compatible metrics
- Endpoint is excluded from the OpenAPI schema
- Each application exposes metrics from its own registry

#### Configuration

| Environment Variable | Default | Description |
|---|---|---|
| `APP_TRACING_SERVICE_NAME` | `multi-provider-ai-backend` | OpenTelemetry service name |

#### Resource Lifecycle

- Shared HTTPX client initialized during application startup
- Metrics and tracing instances created at application construction
- Provider factory and cost calculator initialized during lifespan startup
- Traces flushed before tracer provider shutdown
- Shared HTTPX client closed during application shutdown

#### Verification

- Metrics collector and registry isolation tests
- HTTP metrics middleware tests
- Provider metrics and streaming lifecycle tests
- LLM token usage, cost, and error classification tests
- OpenTelemetry span creation and exception tests
- HTTP-to-provider trace propagation tests
- Application lifecycle and dependency injection tests
- Metrics API endpoint tests
- Full test suite verification
- Ruff lint and formatting checks

**Current limitations:**

- No production trace exporter is configured by default.
- Prometheus scraping and dashboard deployment are not included.
- Authentication and network access restrictions for `/metrics` must be configured at the deployment or infrastructure layer.

### Stage 11 — Database & Repository Layer

#### Database Architecture

- Asynchronous PostgreSQL integration using SQLAlchemy 2.x
- `asyncpg` database driver
- Async database engine and session factory
- Application-level database configuration using Pydantic Settings
- Database engine lifecycle management through FastAPI lifespan
- Connection health checking with `pool_pre_ping`
- Independent `AsyncSession` instances per request
- Shared database engine and session factory through ApplicationContainer

#### Database Models

- Shared declarative Base
- Centralized SQLAlchemy metadata naming conventions
- Reusable timestamp mixin
- UsageRecord model
- Request ID uniqueness constraint
- Token count and estimated cost validation constraints
- Nullable cached token and estimated cost fields
- Server-side timestamp defaults

#### Repository Pattern

- UsageRepository implementation
- Asynchronous database operations
- Usage record creation and retrieval
- Explicit session flushing
- Repository methods do not commit transactions
- Repository dependency injection using FastAPI dependencies
- Request-scoped repository and session lifecycle

#### Transaction Management

- Explicit transaction context manager
- Transaction boundaries controlled outside repositories
- Automatic commit on successful transaction completion
- Automatic rollback when an exception occurs
- Integration tests for commit and rollback behavior

#### Usage Tracking Integration

- UsageService for database persistence
- Usage recording after normal chat completions
- Usage recording after streaming usage events
- Request ID association through request context
- Failure-isolated usage persistence
- Database persistence failures do not replace successful AI responses

#### Database Testing

- Dedicated PostgreSQL test database
- Docker Compose PostgreSQL test service
- Async SQLAlchemy integration test fixtures
- Isolated database transactions for integration tests
- Repository integration tests
- Transaction integration tests
- Database constraint validation tests

#### Database Migrations

- Alembic asynchronous migration environment
- SQLAlchemy model metadata integration
- Automatic migration generation
- Initial `usage_records` migration
- Upgrade and downgrade support
- Schema consistency verification using `alembic check`


### Database Backup and Restore

Production database backups are created using PostgreSQL's custom archive format (`pg_dump -Fc`).

#### Create a Backup

Create the local backup directory:

```bash
mkdir -p backups
```

Create a timestamped backup:

```bash
backup_file="backups/multi_provider_ai_backend_$(date +%Y%m%d_%H%M%S).dump"

sudo docker compose --env-file .env.production \
  exec -T db sh -c \
  'pg_dump \
    -U "$POSTGRES_USER" \
    -d "$POSTGRES_DB" \
    -Fc' > "$backup_file"

backup_exit_code=$?

if [ "$backup_exit_code" -eq 0 ]; then
    echo "Backup created successfully: $backup_file"
    ls -lh "$backup_file"
else
    echo "Backup failed!"
    rm -f "$backup_file"
    exit "$backup_exit_code"
fi
```

#### Validate a Backup

Inspect the archive contents without restoring it:

```bash
sudo docker compose --env-file .env.production \
  exec -T db sh -c 'pg_restore --list' \
  < backups/your_backup_file.dump
```

This checks whether PostgreSQL can read the archive and list its contents. It does not replace a full restore test.

#### Restore to a Separate Test Database

Never test a backup by restoring it over the production database.

Create a separate database in the test PostgreSQL container:

```bash
sudo docker compose -f compose.test.yaml \
  exec -T test-db sh -c \
  'createdb -U "$POSTGRES_USER" multi_provider_ai_backend_restore_test'
```

Restore the backup:

```bash
sudo docker compose -f compose.test.yaml \
  exec -T test-db sh -c \
  'pg_restore \
    --no-owner \
    --no-acl \
    -U "$POSTGRES_USER" \
    -d multi_provider_ai_backend_restore_test' \
  < backups/your_backup_file.dump
```

Verify the restored schema and migration revision:

```bash
sudo docker compose -f compose.test.yaml \
  exec -T test-db sh -c \
  'psql -U "$POSTGRES_USER" \
    -d multi_provider_ai_backend_restore_test \
    -c "SELECT version_num FROM alembic_version;" \
    -c "SELECT COUNT(*) AS usage_records_count FROM usage_records;"'
```

#### Recovery Strategy

- Take a verified backup before applying production migrations.
- Prefer backward-compatible schema changes using the expand-and-contract approach.
- Review migration downgrade operations before using them; downgrades may cause data loss.
- Test backup restoration against a separate database before planning production recovery.
- Production restoration must be performed as a controlled recovery operation, with application writes stopped and the target database explicitly verified.
- Keep backups encrypted, access-controlled, and stored outside the application host when possible.
- Define backup retention and periodically test restoration.

**Note:** The current backup workflow uses `pg_dump` and `pg_restore`. Point-in-Time Recovery (PITR) is not configured; it requires PostgreSQL WAL archiving and additional recovery infrastructure.


#### Verification

- PostgreSQL integration tests
- Database repository and transaction tests
- Database constraint tests
- Migration upgrade and downgrade verification
- Alembic schema consistency checks
- Ruff lint and formatting checks

## Database Setup

The project uses PostgreSQL with SQLAlchemy 2.x asynchronous sessions and `asyncpg`.

### Configuration

Configure the database connection through environment variables:

| Environment Variable | Default | Description |
|---|---|---|
| `APP_DATABASE_URL` | `postgresql+asyncpg://postgres:postgres@localhost:5432/multi_provider_ai_backend` | PostgreSQL connection URL |
| `APP_DATABASE_ECHO` | `false` | Enable SQLAlchemy SQL logging |

The database URL uses the `postgresql+asyncpg` driver.

Example configuration:

```dotenv
APP_DATABASE_URL=postgresql+asyncpg://postgres:postgres@localhost:5432/multi_provider_ai_backend
APP_DATABASE_ECHO=false
```

### Database Migrations

Alembic manages database schema migrations.

Generate a migration after changing SQLAlchemy models:

```bash
uv run alembic revision --autogenerate -m "describe schema change"
```

Review the generated migration file before applying it.

Apply all pending migrations:

```bash
uv run alembic upgrade head
```

Check the current migration revision:

```bash
uv run alembic current
```

List available migration heads:

```bash
uv run alembic heads
```

Check for schema differences between SQLAlchemy models and the database:

```bash
uv run alembic check
```

Roll back the latest migration:

```bash
uv run alembic downgrade -1
```

Roll back all migrations:

```bash
uv run alembic downgrade base
```

**Important:**

- Always review autogenerated migration files before applying them.
- Alembic autogeneration does not guarantee that every schema change is detected correctly.
- Configure `APP_DATABASE_URL` before running migration commands.
- Never point migration commands at a production database without reviewing the migration and following the deployment procedure.


## Health Checks

The application exposes three health endpoints:

| Endpoint | Purpose | Database Required |
|---|---|---|
| `GET /health` | Returns basic application information | No |
| `GET /health/live` | Checks whether the application process is alive | No |
| `GET /health/ready` | Checks whether the application can access PostgreSQL | Yes |

### Liveness

`GET /health/live`

Returns HTTP 200 when the application is running.

This endpoint does not check external dependencies. Database failures do not affect liveness.

Example response:

```json
{
  "status": "ok"
}
```

### Readiness

`GET /health/ready`

Executes a lightweight `SELECT 1` query against PostgreSQL.

Possible responses:

- HTTP 200: Database is available.
- HTTP 503: Database is unavailable or the health check timed out.

The database health check timeout is configurable:

```dotenv
APP_DATABASE_HEALTH_CHECK_TIMEOUT=3.0
```

The default timeout is 3 seconds.

Database errors and internal exception details are never exposed in the public response.

Example successful response:

```json
{
  "status": "ok"
}
```

Example unsuccessful response:

```json
{
  "status": "unavailable"
}
```



### Integration Test Database

A dedicated PostgreSQL database for integration tests is provided through `compose.test.yaml`.

Start the test database:

```bash
sudo docker compose -f compose.test.yaml up -d test-db
```

Check database readiness:

```bash
sudo docker compose -f compose.test.yaml exec test-db \
  pg_isready -U test_user -d multi_provider_ai_backend_test
```

Configure the integration test database URL:

```bash
export TEST_DATABASE_URL="postgresql+asyncpg://test_user:test_password@localhost:55432/multi_provider_ai_backend_test"
```

Run integration tests:

```bash
uv run pytest tests/integration -q
```

Run the complete test suite:

```bash
uv run pytest -q
```

Integration tests create and drop their test schema. They use isolated transactions to prevent test data from persisting between test cases.

**Important:** Do not point `TEST_DATABASE_URL` at a development or production database.



### Separate Migration Test Database

A separate database is used to verify Alembic migrations without interfering with the integration test database.

Create the database:

```bash
sudo docker compose -f compose.test.yaml exec test-db \
  psql -U test_user -d postgres \
  -c "CREATE DATABASE multi_provider_ai_backend_migrations_test;"
```

Configure its connection URL:

```bash
export MIGRATION_DATABASE_URL="postgresql+asyncpg://test_user:test_password@localhost:55432/multi_provider_ai_backend_migrations_test"
```

Run migration commands against this database:

```bash
APP_DATABASE_URL="$MIGRATION_DATABASE_URL" uv run alembic upgrade head
APP_DATABASE_URL="$MIGRATION_DATABASE_URL" uv run alembic current
APP_DATABASE_URL="$MIGRATION_DATABASE_URL" uv run alembic check
```

Test migration rollback and reapplication:

```bash
APP_DATABASE_URL="$MIGRATION_DATABASE_URL" uv run alembic downgrade base
APP_DATABASE_URL="$MIGRATION_DATABASE_URL" uv run alembic upgrade head
```

This database is intended for migration verification, not application integration tests.


## Docker Deployment

The project provides separate Docker Compose configurations for production deployment and integration testing.

| File | Purpose |
|---|---|
| `Dockerfile` | Multi-stage production image |
| `compose.yaml` | Production services (`db`, `migrate`, and `api`) |
| `compose.test.yaml` | PostgreSQL database for integration tests |
| `.dockerignore` | Excludes unnecessary files and secrets from the Docker build context |
| `.env.production.example` | Example production environment configuration |

### Production Environment Configuration

Create the production environment file:

```bash
cp .env.production.example .env.production
```

Before starting the application, configure:

- A strong PostgreSQL password.
- The same password in `POSTGRES_PASSWORD` and `APP_DATABASE_URL`.
- A valid API key for the selected default LLM provider.
- The actual application hostnames in `APP_TRUSTED_HOSTS`.
- The actual frontend origins in `APP_CORS_ORIGINS`.

The example values are intended for local setup and must be adjusted for the deployment environment.

Never commit `.env.production` or include real API keys and passwords in source control.

### Build and Start Production Services

Build the application image and start PostgreSQL, database migrations, and the API:

```bash
sudo docker compose --env-file .env.production \
  up -d --build db migrate api
```

The deployment sequence:

1. Starts PostgreSQL.
2. Waits for the database health check.
3. Runs Alembic migrations.
4. Starts the API after successful migration completion.


**Migration Failure Handling**

The migration service uses `restart: "no"` and the API depends on its successful completion (`service_completed_successfully`).

If a migration fails:

- The migration container exits with a non-zero status.
- Docker Compose does not start the API as part of that deployment.
- The migration error must be investigated before retrying deployment.
- Do not manually mark a failed migration as completed or modify the Alembic version table to bypass the failure.

Inspect migration logs:

```bash
sudo docker compose --env-file .env.production logs migrate
```

After identifying and fixing the cause, retry the deployment:

```bash
sudo docker compose --env-file .env.production \
  up -d --build db migrate api
```

Verify that the migration service completed successfully and that the API is healthy before considering the deployment complete.


The API is exposed on the port configured by `API_PORT` (default: `8000`):

```text
http://localhost:8000
```

### Verify Deployment

Check service status:

```bash
sudo docker compose --env-file .env.production ps
```

Check application liveness:

```bash
curl -i http://localhost:8000/health/live
```

Check application readiness and database connectivity:

```bash
curl -i http://localhost:8000/health/ready
```

Check application information:

```bash
curl -i http://localhost:8000/health
```

The API container also has a Docker health check that monitors the liveness endpoint.

### View Application Logs

Follow API logs:

```bash
sudo docker compose --env-file .env.production logs -f api
```

View migration logs:

```bash
sudo docker compose --env-file .env.production logs migrate
```

### Stop Production Services

Stop and remove production containers:

```bash
sudo docker compose --env-file .env.production down
```

Named database volumes are preserved when using `down` without `-v`.

**Warning:** Removing volumes with `down -v` permanently deletes the associated database data.

### Integration Test Database

The test database runs independently from the production services:

```bash
sudo docker compose -f compose.test.yaml up -d test-db
```

Configure `TEST_DATABASE_URL` and `MIGRATION_DATABASE_URL` as described in the Database Setup section before running the test suite.

The test and production environments use separate Compose configurations and separate PostgreSQL volumes.

## Project Structure

```text
multi-provider-ai-backend/
├── migrations/
│   ├── versions/
│   │   └── edbcf1e19a86_create_usage_records_table.py
│   ├── env.py
│   └── script.py.mako
├── src/
│   └── multi_provider_ai_backend/
│       ├── api/
│       │   └── routes/
│       ├── core/
│       ├── schemas/
│       ├── dependencies/
│       │   ├── container.py
│       │   ├── chat.py
│       │   ├── streaming.py
│       │   └── repositories.py
│       ├── providers/
│       │   ├── gemini/
│       │   ├── coarena/
│       │   ├── base.py
│       │   ├── factory.py
│       │   ├── models.py
│       │   └── sse.py
│       ├── services/
│       │   ├── chat.py
│       │   ├── streaming.py
│       │   ├── cost.py
│       │   └── usage.py
│       ├── prompts/
│       │   └── templates/
│       ├── resilience/
│       ├── middleware/
│       ├── observability/
│       ├── db/
│       │   ├── base.py
│       │   ├── engine.py
│       │   ├── mixins.py
│       │   ├── session.py
│       │   └── transaction.py
│       ├── models/
│       │   └── usage.py
│       └── repositories/
│           └── usage.py
├── tests/
│   ├── unit/
│   ├── integration/
│   │   ├── conftest.py
│   │   ├── test_usage_repository.py
│   │   ├── test_database_transactions.py
│   │   └── test_database_constraints.py
│   └── api/
├── .github/
│   └── workflows/
├── .dockerignore
├── .env.example
├── .env.production.example
├── .gitignore
├── .pre-commit-config.yaml
├── alembic.ini
├── compose.yaml
├── compose.test.yaml
├── Dockerfile
├── pyproject.toml
├── uv.lock
└── README.md
```

## Development Workflow

Install dependencies:

```bash
uv sync --all-groups
```

Create a local environment file:

```bash
cp .env.example .env
```

Run the application using the project's configured ASGI application entry point.

Run tests:

```bash
uv run pytest -q
```

Run Ruff lint checks:

```bash
uv run ruff check .
```

Run Ruff formatting checks:

```bash
uv run ruff format --check .
```

Apply Ruff formatting:

```bash
uv run ruff format .
```

Run pre-commit hooks:

```bash
uv run pre-commit run --all-files
```
## Continuous Integration (CI)

The project uses GitHub Actions for automated continuous integration.

Workflow file:

```text
.github/workflows/ci.yaml
```

### Workflow Triggers

The CI workflow runs on:

- Pushes to the `master` and `main` branches.
- Pull requests targeting the `master` and `main` branches.
- Manual execution through GitHub Actions (`workflow_dispatch`).

### CI Jobs

The workflow contains five independent jobs:

| Job | Description |
|---|---|
| Code Quality | Installs project dependencies and runs Ruff lint and formatting checks. |
| Unit and API Tests | Runs unit tests and API tests using pytest. |
| PostgreSQL Integration Tests | Starts a temporary PostgreSQL 17 service and runs database integration tests. |
| Alembic Migration Tests | Creates a separate PostgreSQL database, applies migrations, and checks migration consistency. |
| Docker Image Build | Builds the production Docker image to validate the Dockerfile and image configuration. |

### PostgreSQL Testing

GitHub Actions uses temporary PostgreSQL 17 services for integration and migration tests.

The two test jobs use separate databases to prevent schema creation and cleanup in integration tests from interfering with Alembic migration validation.

No external LLM provider API keys are required for the current CI pipeline.

### Docker Build

The Docker job builds the production image locally within the GitHub Actions runner.

The current workflow validates the image build but does not publish it to a container registry or deploy the application.

### Permissions and Security

The workflow uses read-only repository contents permission:

```yaml
permissions:
  contents: read
```

No production secrets or provider API keys are stored in the CI workflow.

## Project Status

- Stage 0 — Project Initialization: Completed
- Stage 1 — Application Foundation: Completed
- Stage 2 — Observability and Error Handling: Completed
- Stage 3 — LLM Provider Architecture: Completed
- Stage 4 — Chat Service & API: Completed
- Stage 5 — Prompt Engineering & Management: Completed
- Stage 6 — Provider Reliability & Resilience: Completed
- Stage 7 — Structured Outputs & Response Validation: Completed
- Stage 8 — Streaming Responses: Completed
- Stage 9 — Token Usage & Cost Tracking: Completed
- Stage 10 — Observability & Monitoring: Completed
- Stage 11 — Database & Repository Layer: Completed
- Stage 12 — Production Readiness: In Progress

### Upcoming Stages

No later stage has been scheduled yet.


## Current Limitations

- No production trace exporter is configured by default.
- Prometheus scraping and dashboard deployment are not included.
- Authentication and authorization are not yet implemented.
- Continuous deployment and automated production deployment are not yet implemented.
- Automated database backup scheduling and point-in-time recovery (PITR) are not configured.

## License

This project is currently under development. Add an appropriate license before distributing or reusing it publicly.
