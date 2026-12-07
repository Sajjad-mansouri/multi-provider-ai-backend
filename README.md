# Multi-Provider AI Backend Starter

A modular FastAPI backend designed to provide a provider-independent foundation for AI-powered applications.

The project currently supports Gemini and Coarena through separate provider adapters. Coarena exposes an OpenAI-compatible API; this project does not use the official OpenAI API directly.

## Tech Stack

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
- Async-safe state transitions with asyncio.Lock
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

Implemented.

#### Observability Architecture

- Application-level `MetricsCollector` and `TracingManager`.
- Independent Prometheus `CollectorRegistry` for each application instance.
- Application container manages shared observability dependencies.
- Provider instrumentation is integrated through provider decorators.
- Chat services receive tracing and metrics dependencies through dependency injection.

#### HTTP Metrics

- Total HTTP requests by method, route, and status code.
- HTTP request duration histogram.
- Metrics middleware records requests, including failed requests.
- Non-HTTP ASGI scopes are ignored.

#### LLM and Provider Metrics

- Total provider requests by provider, model, and status.
- Provider request duration.
- Total input and output tokens.
- Estimated LLM cost in USD.
- LLM errors classified by error type.
- Streaming request outcomes: success, error, and early close.
- Streaming duration and content chunk counts.
- Early stream closure tracking.

#### Distributed Tracing

- OpenTelemetry SDK integration.
- Independent `TracerProvider` per application instance.
- Configurable service name through `APP_TRACING_SERVICE_NAME`.
- FastAPI server request instrumentation.
- Provider-level spans and exception recording.
- Trace context propagation across HTTP, chat services, and providers.
- Streaming trace lifecycle and error tracking.
- Explicit trace flushing and shutdown during application cleanup.

#### Metrics Endpoint

- `GET /metrics` exposes Prometheus-compatible metrics.
- Endpoint is excluded from the OpenAPI schema.
- Each application exposes metrics from its own registry.

#### Configuration

Observability-related configuration:

| Environment Variable | Default | Description |
|---|---|---|
| `APP_TRACING_SERVICE_NAME` | `multi-provider-ai-backend` | OpenTelemetry service name |

#### Resource Lifecycle

- Shared HTTPX client initialized during application startup.
- Metrics and tracing instances created at application construction.
- Provider factory and cost calculator initialized during lifespan startup.
- Traces flushed before tracer provider shutdown.
- Shared HTTPX client closed during application shutdown.

#### Verification

- Metrics collector and registry isolation tests.
- HTTP metrics middleware tests.
- Provider metrics and streaming lifecycle tests.
- LLM token usage, cost, and error classification tests.
- OpenTelemetry span creation and exception tests.
- HTTP-to-provider trace propagation tests.
- Application lifecycle and dependency injection tests.
- Metrics API endpoint tests.
- Full test suite verification.
- Ruff lint and formatting checks.

**Current limitations:**

- No production trace exporter is configured by default.
- Prometheus scraping and dashboard deployment are not included.
- Authentication and network access restrictions for `/metrics` must be configured at the deployment or infrastructure layer.


### Stage 11 — Database & Repository Layer

Upcoming.

### Stage 12 — Production Readiness

Upcoming.

## Project Structure

```text
multi-provider-ai-backend/
├── src/
│   └── multi_provider_ai_backend/
│       ├── api/
│       │   └── routes/
│       ├── core/
│       ├── schemas/
│       ├── dependencies/
│       ├── providers/
│       │   ├── gemini/
│       │   ├── coarena/
│       │   ├── base.py
│       │   ├── models.py
│       │   └── sse.py
│       ├── services/
│       ├── prompts/
│       │   └── templates/
│       ├── resilience/
│       ├── middleware/
│       ├── observability/
│       ├── db/
│       └── repositories/
├── tests/
│   ├── unit/
│   ├── integration/
│   └── api/
├── .github/
│   └── workflows/
├── .env.example
├── .gitignore
├── .pre-commit-config.yaml
├── pyproject.toml
├── uv.lock
└── README.md
```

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

Upcoming stages:

- Stage 11 — Database & Repository Layer
- Stage 12 — Production Readiness