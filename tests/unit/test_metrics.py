from decimal import Decimal

import pytest
from prometheus_client import CollectorRegistry, generate_latest

from multi_provider_ai_backend.core.exceptions import (
    CircuitBreakerOpenException,
    ProviderAPIException,
    StructuredOutputParsingException,
)
from multi_provider_ai_backend.observability.metrics import (
    LLMErrorType,
    MetricsCollector,
)


def test_metrics_collector_creates_independent_registry() -> None:
    first = MetricsCollector()
    second = MetricsCollector()

    assert first.registry is not second.registry


def test_http_metrics_are_recorded() -> None:
    collector = MetricsCollector()

    collector.observe_http_request(
        method="POST",
        route="/chat/completions",
        status_code=200,
        duration=0.25,
    )

    output = generate_latest(collector.registry).decode()

    assert (
        'http_requests_total{method="POST",route="/chat/completions",status_code="200"} 1.0'
        in output
    )
    assert "http_request_duration_seconds_count" in output


def test_provider_metrics_are_recorded() -> None:
    collector = MetricsCollector()

    collector.observe_provider_request(
        provider="gemini",
        model="gemini-2.5-flash",
        status="success",
        duration=1.5,
    )

    output = generate_latest(collector.registry).decode()

    assert (
        'provider_requests_total{model="gemini-2.5-flash",provider="gemini",status="success"} 1.0'
        in output
    )
    assert "provider_request_duration_seconds_count" in output


def test_metrics_can_use_explicit_registry() -> None:
    registry = CollectorRegistry()

    collector = MetricsCollector(registry=registry)

    assert collector.registry is registry


def test_metrics_do_not_share_data_between_collectors() -> None:
    first = MetricsCollector()
    second = MetricsCollector()

    first.observe_http_request(
        method="GET",
        route="/health",
        status_code=200,
        duration=0.01,
    )

    first_output = generate_latest(first.registry).decode()
    second_output = generate_latest(second.registry).decode()

    assert 'http_requests_total{method="GET",route="/health",status_code="200"} 1.0' in first_output
    assert (
        'http_requests_total{method="GET",route="/health",status_code="200"} 1.0'
        not in second_output
    )


def test_llm_token_usage_metrics_are_recorded() -> None:
    collector = MetricsCollector()

    collector.observe_llm_token_usage(
        provider="gemini",
        model="gemini-2.5-flash",
        input_tokens=100,
        output_tokens=50,
    )

    output = generate_latest(collector.registry).decode()

    assert 'llm_input_tokens_total{model="gemini-2.5-flash",provider="gemini"} 100.0' in output
    assert 'llm_output_tokens_total{model="gemini-2.5-flash",provider="gemini"} 50.0' in output


def test_llm_token_usage_metrics_accumulate_multiple_requests() -> None:
    collector = MetricsCollector()

    collector.observe_llm_token_usage(
        provider="gemini",
        model="gemini-2.5-flash",
        input_tokens=100,
        output_tokens=50,
    )

    collector.observe_llm_token_usage(
        provider="gemini",
        model="gemini-2.5-flash",
        input_tokens=200,
        output_tokens=75,
    )

    output = generate_latest(collector.registry).decode()

    assert 'llm_input_tokens_total{model="gemini-2.5-flash",provider="gemini"} 300.0' in output
    assert 'llm_output_tokens_total{model="gemini-2.5-flash",provider="gemini"} 125.0' in output


def test_llm_token_usage_metrics_separate_providers_and_models() -> None:
    collector = MetricsCollector()

    collector.observe_llm_token_usage(
        provider="gemini",
        model="gemini-2.5-flash",
        input_tokens=100,
        output_tokens=50,
    )

    collector.observe_llm_token_usage(
        provider="coarena",
        model="gpt-6-luna",
        input_tokens=200,
        output_tokens=80,
    )

    output = generate_latest(collector.registry).decode()

    assert 'llm_input_tokens_total{model="gemini-2.5-flash",provider="gemini"} 100.0' in output
    assert 'llm_output_tokens_total{model="gemini-2.5-flash",provider="gemini"} 50.0' in output
    assert 'llm_input_tokens_total{model="gpt-6-luna",provider="coarena"} 200.0' in output
    assert 'llm_output_tokens_total{model="gpt-6-luna",provider="coarena"} 80.0' in output


def test_llm_token_usage_metrics_accept_zero_tokens() -> None:
    collector = MetricsCollector()

    collector.observe_llm_token_usage(
        provider="gemini",
        model="gemini-2.5-flash",
        input_tokens=0,
        output_tokens=0,
    )

    output = generate_latest(collector.registry).decode()

    assert 'llm_input_tokens_total{model="gemini-2.5-flash",provider="gemini"} 0.0' in output
    assert 'llm_output_tokens_total{model="gemini-2.5-flash",provider="gemini"} 0.0' in output


@pytest.mark.parametrize(
    ("input_tokens", "output_tokens"),
    [
        (-1, 10),
        (10, -1),
        (-1, -1),
    ],
)
def test_llm_token_usage_metrics_reject_negative_values(
    input_tokens: int,
    output_tokens: int,
) -> None:
    collector = MetricsCollector()

    with pytest.raises(ValueError, match="Token counts must be non-negative"):
        collector.observe_llm_token_usage(
            provider="gemini",
            model="gemini-2.5-flash",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )


def test_llm_estimated_cost_metric_is_recorded() -> None:
    collector = MetricsCollector()

    collector.observe_llm_estimated_cost(
        provider="gemini",
        model="gemini-2.5-flash",
        estimated_cost=Decimal("0.0205"),
    )

    output = generate_latest(collector.registry).decode()

    assert (
        'llm_estimated_cost_usd_total{model="gemini-2.5-flash",provider="gemini"} 0.0205' in output
    )


def test_llm_estimated_cost_metric_accumulates_multiple_requests() -> None:
    collector = MetricsCollector()

    collector.observe_llm_estimated_cost(
        provider="gemini",
        model="gemini-2.5-flash",
        estimated_cost=Decimal("0.0205"),
    )

    collector.observe_llm_estimated_cost(
        provider="gemini",
        model="gemini-2.5-flash",
        estimated_cost=Decimal("0.0095"),
    )

    output = generate_latest(collector.registry).decode()

    assert 'llm_estimated_cost_usd_total{model="gemini-2.5-flash",provider="gemini"} 0.03' in output


def test_llm_estimated_cost_metric_separates_providers_and_models() -> None:
    collector = MetricsCollector()

    collector.observe_llm_estimated_cost(
        provider="gemini",
        model="gemini-2.5-flash",
        estimated_cost=Decimal("0.02"),
    )

    collector.observe_llm_estimated_cost(
        provider="coarena",
        model="gpt-6-luna",
        estimated_cost=Decimal("0.05"),
    )

    output = generate_latest(collector.registry).decode()

    assert 'llm_estimated_cost_usd_total{model="gemini-2.5-flash",provider="gemini"} 0.02' in output
    assert 'llm_estimated_cost_usd_total{model="gpt-6-luna",provider="coarena"} 0.05' in output


def test_llm_estimated_cost_metric_accepts_zero() -> None:
    collector = MetricsCollector()

    collector.observe_llm_estimated_cost(
        provider="gemini",
        model="gemini-2.5-flash",
        estimated_cost=Decimal("0"),
    )

    output = generate_latest(collector.registry).decode()

    assert 'llm_estimated_cost_usd_total{model="gemini-2.5-flash",provider="gemini"} 0.0' in output


@pytest.mark.parametrize(
    "estimated_cost",
    [
        Decimal("-0.01"),
        Decimal("NaN"),
        Decimal("Infinity"),
        Decimal("-Infinity"),
    ],
)
def test_llm_estimated_cost_metric_rejects_invalid_values(
    estimated_cost: Decimal,
) -> None:
    collector = MetricsCollector()

    with pytest.raises(
        ValueError,
        match="Estimated cost must be finite and non-negative",
    ):
        collector.observe_llm_estimated_cost(
            provider="gemini",
            model="gemini-2.5-flash",
            estimated_cost=estimated_cost,
        )


def test_llm_error_metric_is_recorded() -> None:
    collector = MetricsCollector()

    collector.observe_llm_error(
        provider="gemini",
        model="gemini-2.5-flash",
        error=ProviderAPIException(
            provider="gemini",
            provider_status_code=500,
        ),
    )

    output = generate_latest(collector.registry).decode()

    assert (
        "llm_errors_total"
        '{error_type="provider_api_error",model="gemini-2.5-flash",provider="gemini"} 1.0'
    ) in output


def test_llm_error_metric_accumulates_multiple_errors() -> None:
    collector = MetricsCollector()

    for _ in range(3):
        collector.observe_llm_error(
            provider="gemini",
            model="gemini-2.5-flash",
            error=ProviderAPIException(
                provider="gemini",
                provider_status_code=500,
            ),
        )

    output = generate_latest(collector.registry).decode()

    assert (
        "llm_errors_total"
        '{error_type="provider_api_error",model="gemini-2.5-flash",provider="gemini"} 3.0'
    ) in output


def test_llm_error_metric_separates_error_types() -> None:
    collector = MetricsCollector()

    collector.observe_llm_error(
        provider="gemini",
        model="gemini-2.5-flash",
        error=ProviderAPIException(
            provider="gemini",
            provider_status_code=500,
        ),
    )

    collector.observe_llm_error(
        provider="gemini",
        model="gemini-2.5-flash",
        error=StructuredOutputParsingException(),
    )

    output = generate_latest(collector.registry).decode()

    assert (
        "llm_errors_total"
        '{error_type="provider_api_error",model="gemini-2.5-flash",provider="gemini"} 1.0'
    ) in output
    assert (
        "llm_errors_total"
        '{error_type="structured_output_parsing_error",model="gemini-2.5-flash",provider="gemini"}'
        " 1.0"
    ) in output


def test_llm_error_metric_separates_providers_and_models() -> None:
    collector = MetricsCollector()

    collector.observe_llm_error(
        provider="gemini",
        model="gemini-2.5-flash",
        error=ProviderAPIException(
            provider="gemini",
            provider_status_code=500,
        ),
    )

    collector.observe_llm_error(
        provider="coarena",
        model="gpt-6-luna",
        error=RuntimeError("Unexpected provider failure"),
    )

    output = generate_latest(collector.registry).decode()

    assert (
        "llm_errors_total"
        '{error_type="provider_api_error",model="gemini-2.5-flash",provider="gemini"} 1.0'
    ) in output
    assert (
        'llm_errors_total{error_type="unexpected_error",model="gpt-6-luna",provider="coarena"} 1.0'
        in output
    )


@pytest.mark.parametrize(
    ("error", "expected_type"),
    [
        (
            CircuitBreakerOpenException(
                provider="gemini",
                retry_after_seconds=5.0,
            ),
            LLMErrorType.CIRCUIT_BREAKER_OPEN,
        ),
        (
            ProviderAPIException(
                provider="gemini",
                provider_status_code=429,
            ),
            LLMErrorType.PROVIDER_API_ERROR,
        ),
        (
            StructuredOutputParsingException(),
            LLMErrorType.STRUCTURED_OUTPUT_PARSING_ERROR,
        ),
        (
            RuntimeError("Unexpected error"),
            LLMErrorType.UNEXPECTED_ERROR,
        ),
    ],
)
def test_llm_error_types_are_classified(
    error: Exception,
    expected_type: LLMErrorType,
) -> None:
    collector = MetricsCollector()

    collector.observe_llm_error(
        provider="gemini",
        model="gemini-2.5-flash",
        error=error,
    )

    output = generate_latest(collector.registry).decode()

    assert f'error_type="{expected_type.value}"' in output
