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
- POST /chat/completions endpoint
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
│       │   └── coarena/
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