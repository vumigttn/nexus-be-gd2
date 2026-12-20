import math
import pytest
from app.services import ai_explanation as mod


def _portfolio(total_inv=10000.0, weights=None, amounts=None, scores=None):
    return {
        "scores": scores if scores is not None else {"AAPL": 82.5, "MSFT": 75.0},
        "allocation": {
            "total_investment": total_inv,
            "applied_cap_percent": 35.0,
            "weights_percent": weights if weights is not None else {"AAPL": 35.0, "MSFT": 35.0},
            "amount_allocated": amounts if amounts is not None else {"AAPL": 3500.0, "MSFT": 3500.0},
        },
    }


def _valid_text(extra=""):
    return (
        "Tóm tắt tổng vốn $10,000. Phân bổ AAPL và MSFT theo RSI, MACD, BETA, CAP. "
        + ("x" * 120)
        + extra
    )


def test_prompt_builder_empty_and_none_metrics():
    prompt = mod.PromptBuilder.build_user_prompt(
        {"scores": {}, "allocation": {}},
        {"AAPL": {"performance": {"total_return_1y": None}, "risk_metrics": {"annual_volatility": None}}},
    )
    assert "tong_von_dau_tu_usd" in prompt


def test_guardrail_rejects_unknown_symbol():
    ok, errors = mod.GuardrailValidator.validate("Mua NVDA ngay $10,000 " + "x" * 120, _portfolio())
    assert not ok
    assert any("NVDA" in e for e in errors)


def test_guardrail_nan_total_investment():
    with pytest.raises((ValueError, TypeError, OverflowError)):
        mod.GuardrailValidator.validate(_valid_text(), _portfolio(total_inv=float("nan")))


def test_fallback_none_amount(monkeypatch):
    def _boom(self, prompt, system_instruction):
        raise TimeoutError("LLM timeout")

    monkeypatch.setattr(mod.LLMClientWrapper, "generate_text_with_retry", _boom)
    with pytest.raises((TypeError, ValueError)):
        mod.AIExplanationService.generate_explanation(_portfolio(amounts={"AAPL": None, "MSFT": 3500.0}), {})


def test_large_scale_prompt():
    symbols = [f"STK{i}" for i in range(200)]
    portfolio = _portfolio(
        total_inv=1_000_000.0,
        weights={s: 0.5 for s in symbols},
        amounts={s: 5000.0 for s in symbols},
        scores={s: 50.0 for s in symbols},
    )
    prompt = mod.PromptBuilder.build_user_prompt(portfolio, {})
    assert "STK199" in prompt


def test_guardrail_rejects_short_response():
    ok, errors = mod.GuardrailValidator.validate("Tổng vốn $10,000", _portfolio())
    assert not ok
    assert any("ngắn" in e for e in errors)


def test_guardrail_rejects_refusal_keywords():
    ok, errors = mod.GuardrailValidator.validate(_valid_text(" Xin lỗi, không thể thực hiện."), _portfolio())
    assert not ok
    assert any("từ chối" in e for e in errors)


def test_guardrail_allows_safe_financial_tokens():
    text = "Vốn $10,000 USD RSI MACD SMA BETA CAP SCORE JSON AI API BUY SELL HOLD " + "y" * 100
    ok, errors = mod.GuardrailValidator.validate(text, _portfolio(scores={}))
    assert ok and errors == []


def test_guardrail_zero_investment_skips_amount_error():
    ok, errors = mod.GuardrailValidator.validate("Phân bổ AAPL " + "z" * 120, _portfolio(total_inv=0.0))
    assert ok and errors == []


def test_guardrail_accepts_plain_number_amount():
    ok, errors = mod.GuardrailValidator.validate("Tổng vốn 10000 cho AAPL " + "a" * 120, _portfolio())
    assert ok and errors == []


def test_guardrail_inf_total_investment_raises():
    with pytest.raises((ValueError, OverflowError)):
        mod.GuardrailValidator.validate(_valid_text(), _portfolio(total_inv=float("inf")))


def test_guardrail_multiple_unknown_symbols():
    ok, errors = mod.GuardrailValidator.validate("Xem TSLA và AMZN vốn $10,000 " + "b" * 120, _portfolio())
    assert not ok
    assert "TSLA" in errors[0] and "AMZN" in errors[0]


def test_prompt_builder_negative_and_zero_metrics():
    analytics = {
        "AAPL": {
            "performance": {"total_return_1y": -0.45},
            "risk_metrics": {"annual_volatility": 0.0, "max_drawdown": -0.8, "beta": -1.2},
            "trend_indicators": {"rsi_14": 0, "macd": {"is_bullish": False}},
        }
    }
    prompt = mod.PromptBuilder.build_user_prompt(_portfolio(total_inv=0.0), analytics)
    assert "-45.00%" in prompt and "-80.00%" in prompt


def test_prompt_builder_missing_nested_dicts():
    prompt = mod.PromptBuilder.build_user_prompt({"scores": {"AAPL": 60.0}}, {})
    assert "AAPL" in prompt and "10000.0" in prompt


def test_prompt_builder_default_cap_and_system_rules():
    sys_msg = mod.PromptBuilder.get_system_instruction()
    assert "35%" in sys_msg and "JSON" in sys_msg


def test_llm_wrapper_inactive_without_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    wrapper = mod.LLMClientWrapper(api_key="")
    with pytest.raises(RuntimeError):
        wrapper.generate_text_with_retry("hi", "sys")


def test_generate_explanation_valid_ai_passes_guardrail(monkeypatch):
    monkeypatch.setattr(mod.LLMClientWrapper, "generate_text_with_retry", lambda self, prompt, system_instruction: _valid_text())
    res = mod.AIExplanationService.generate_explanation(_portfolio(), {})
    assert res["is_ai_generated"] is True and res["guardrail_passed"] is True and res["validation_errors"] == []


def test_generate_explanation_guardrail_fail_triggers_fallback(monkeypatch):
    monkeypatch.setattr(mod.LLMClientWrapper, "generate_text_with_retry", lambda self, prompt, system_instruction: "NVDA quá ngắn")
    res = mod.AIExplanationService.generate_explanation(_portfolio(), {})
    assert res["is_ai_generated"] is False and res["guardrail_passed"] is False
    assert "AAPL" in res["explanation_markdown"]


def test_generate_explanation_fallback_valid_portfolio(monkeypatch):
    monkeypatch.setattr(
        mod.LLMClientWrapper,
        "generate_text_with_retry",
        lambda self, prompt, system_instruction: (_ for _ in ()).throw(RuntimeError("down")),
    )
    res = mod.AIExplanationService.generate_explanation(_portfolio(), {})
    assert res["is_ai_generated"] is False and "$3,500.00" in res["explanation_markdown"]


def test_large_scale_1000_symbols_and_guardrail():
    symbols = [f"S{i:04d}" for i in range(1000)]
    portfolio = _portfolio(
        total_inv=5_000_000.0,
        weights={s: 0.1 for s in symbols},
        amounts={s: 5000.0 for s in symbols},
        scores={s: 70.0 for s in symbols},
    )
    prompt = mod.PromptBuilder.build_user_prompt(portfolio, {})
    assert "S0999" in prompt
    ok, _ = mod.GuardrailValidator.validate("Tổng vốn $5,000,000 " + "x" * 120, portfolio)
    assert ok

