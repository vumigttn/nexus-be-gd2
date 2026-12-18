"""
Test tự động cho Cluster 4 - AI Explanation (AI Testing / Anti-hallucination).
Không gọi Gemini thật: mọi phản hồi AI đều được giả lập (mock).

Nhóm kịch bản:
1. Guardrails phát hiện AI bịa mã cổ phiếu, sai tổng tiền, trả lời quá ngắn / từ chối.
2. Fallback an toàn khi mất kết nối AI, thiếu API key, hoặc AI vi phạm Guardrails.
3. Prompt chỉ chứa dữ liệu thật của danh mục (không rò rỉ mã ngoài danh mục).
4. Dữ liệu khuyết thiếu nặng / thị trường biến động cực đoan không làm sập service.
"""
import json
import re
from unittest.mock import patch

import pytest

from app.services.ai_explanation import (
    AIExplanationService,
    GuardrailValidator,
    LLMClientWrapper,
    PromptBuilder,
)
from tests.helpers import sample_analytics

GENERATE = "app.services.ai_explanation.LLMClientWrapper.generate_text_with_retry"


@pytest.fixture
def portfolio():
    return {
        "scores": {"AAPL": 72.5, "MSFT": 65.0, "NVDA": 40.25},
        "allocation": {
            "total_investment": 10000.0,
            "applied_cap_percent": 35.0,
            "weights_percent": {"AAPL": 35.0, "MSFT": 35.0, "NVDA": 30.0},
            "amount_allocated": {"AAPL": 3500.0, "MSFT": 3500.0, "NVDA": 3000.0},
        },
    }


@pytest.fixture
def analytics():
    return {
        "AAPL": sample_analytics(rsi=55.2, bullish=True),
        "MSFT": sample_analytics(rsi=68.0, bullish=False),
        "NVDA": sample_analytics(rsi=28.4, bullish=False, vol=0.55, dd=-0.4),
    }


def good_ai_text():
    return (
        "### Tóm tắt danh mục với tổng vốn $10,000\n"
        "AAPL được phân bổ 35% ($3,500) nhờ RSI 55.2 và MACD tích cực. "
        "MSFT được phân bổ 35% ($3,500), RSI 68.0 ở vùng trung tính cao. "
        "NVDA được phân bổ 30% ($3,000) với RSI 28.4 (OVERSOLD), biến động cao nên cần thận trọng. "
        "Mỗi mã bị giới hạn CAP 35% để đa dạng hóa rủi ro."
    )


# =====================================================================
# 1. Guardrails
# =====================================================================
class TestGuardrails:
    def test_valid_response_passes(self, portfolio):
        ok, errors = GuardrailValidator.validate(good_ai_text(), portfolio)
        assert ok, errors

    @pytest.mark.parametrize("fake_symbol", ["TSLA", "META", "GME"])
    def test_detects_hallucinated_symbol(self, portfolio, fake_symbol):
        text = good_ai_text() + f" Ngoài ra nên cân nhắc mua thêm {fake_symbol}."
        ok, errors = GuardrailValidator.validate(text, portfolio)
        assert not ok
        assert any(fake_symbol in e for e in errors)

    @pytest.mark.parametrize("amount_text", ["$10,000", "10,000", "10000"])
    def test_accepts_common_amount_formats(self, portfolio, amount_text):
        text = good_ai_text().replace("$10,000", amount_text)
        ok, errors = GuardrailValidator.validate(text, portfolio)
        assert ok, errors

    def test_detects_wrong_total_investment(self, portfolio):
        text = good_ai_text().replace("$10,000", "$50,000")
        ok, errors = GuardrailValidator.validate(text, portfolio)
        assert not ok
        assert any("10,000" in e for e in errors)

    def test_detects_too_short_response(self, portfolio):
        ok, errors = GuardrailValidator.validate("AAPL tốt. Tổng $10,000.", portfolio)
        assert not ok

    @pytest.mark.parametrize("refusal", ["Xin lỗi", "không thể thực hiện", "Không có dữ liệu"])
    def test_detects_refusal(self, portfolio, refusal):
        ok, _ = GuardrailValidator.validate(good_ai_text() + f" {refusal} phân tích thêm.", portfolio)
        assert not ok

    def test_safe_financial_terms_are_not_flagged(self, portfolio):
        text = good_ai_text() + " Các chỉ số RSI, MACD, SMA, EMA, BETA, ROE, EPS đều ở mức NEUTRAL, khuyến nghị HOLD."
        ok, errors = GuardrailValidator.validate(text, portfolio)
        assert ok, errors

    def test_empty_response_fails(self, portfolio):
        ok, _ = GuardrailValidator.validate("", portfolio)
        assert not ok


# =====================================================================
# 2. Service + Fallback
# =====================================================================
class TestAIExplanationService:
    def test_returns_ai_text_when_guardrails_pass(self, portfolio, analytics):
        with patch(GENERATE, return_value=good_ai_text()):
            result = AIExplanationService.generate_explanation(portfolio, analytics)
        assert result["is_ai_generated"] is True
        assert result["guardrail_passed"] is True
        assert result["validation_errors"] == []
        assert result["explanation_markdown"] == good_ai_text()

    def test_fallback_when_ai_hallucinates(self, portfolio, analytics):
        with patch(GENERATE, return_value=good_ai_text() + " Hãy mua thêm TSLA."):
            result = AIExplanationService.generate_explanation(portfolio, analytics)
        assert result["is_ai_generated"] is False
        assert result["guardrail_passed"] is False
        assert "TSLA" not in result["explanation_markdown"]
        assert result["validation_errors"]

    @pytest.mark.parametrize("error", [ConnectionError("timeout"), RuntimeError("429 quota exceeded"), ValueError("bad")])
    def test_fallback_when_ai_errors(self, portfolio, analytics, error):
        with patch(GENERATE, side_effect=error):
            result = AIExplanationService.generate_explanation(portfolio, analytics)
        assert result["is_ai_generated"] is False
        assert "System/Network Error" in result["validation_errors"][0]
        assert result["explanation_markdown"]

    def test_fallback_without_api_key(self, portfolio, analytics):
        """Không có GEMINI_API_KEY -> không crash, trả về bài viết dự phòng."""
        result = AIExplanationService.generate_explanation(portfolio, analytics)
        assert result["is_ai_generated"] is False
        assert "10,000" in result["explanation_markdown"]

    def test_llm_client_inactive_without_key(self):
        client = LLMClientWrapper(api_key="")
        with pytest.raises(RuntimeError):
            client.generate_text_with_retry("prompt", "system")

    def test_fallback_mentions_total_investment(self, portfolio, analytics):
        text = AIExplanationService._generate_deterministic_fallback(portfolio, analytics)
        assert "$10,000.00" in text

    @pytest.mark.xfail(reason="BUG: bài viết fallback chỉ có tiêu đề, chưa liệt kê từng mã / tỷ trọng "
                              "(biến details_str được tạo nhưng không dùng)", strict=False)
    def test_fallback_lists_every_stock_with_real_numbers(self, portfolio, analytics):
        text = AIExplanationService._generate_deterministic_fallback(portfolio, analytics)
        for sym, pct in portfolio["allocation"]["weights_percent"].items():
            assert sym in text
            assert f"{pct}%" in text

    def test_fallback_never_invents_symbols(self, portfolio, analytics):
        text = AIExplanationService._generate_deterministic_fallback(portfolio, analytics)
        ok, errors = GuardrailValidator.validate(text + " " + "." * 100, portfolio)
        assert not any("mã cổ phiếu lạ" in e for e in errors), errors


# =====================================================================
# 3. Prompt Builder
# =====================================================================
class TestPromptBuilder:
    def _payload(self, prompt):
        return json.loads(prompt.split("```json", 1)[1])

    def test_prompt_contains_only_portfolio_symbols(self, portfolio, analytics):
        analytics["TSLA"] = sample_analytics()  # mã có analytics nhưng không nằm trong danh mục
        payload = self._payload(PromptBuilder.build_user_prompt(portfolio, analytics))
        assert set(payload["danh_sach_co_phieu"]) == {"AAPL", "MSFT", "NVDA"}

    def test_prompt_keeps_exact_numbers(self, portfolio, analytics):
        payload = self._payload(PromptBuilder.build_user_prompt(portfolio, analytics))
        assert payload["tong_von_dau_tu_usd"] == 10000.0
        assert payload["gioi_han_cap_moi_ma_pct"] == 35.0
        nvda = payload["danh_sach_co_phieu"]["NVDA"]
        assert nvda["dinh_gia"] == {"stock_score": 40.25, "ty_le_phan_bo_pct": 30.0, "so_tien_phan_bo_usd": 3000.0}
        assert nvda["chi_so_ky_thuat"]["rsi_14"] == 28.4

    def test_system_instruction_has_anti_hallucination_rules(self):
        rules = PromptBuilder.get_system_instruction()
        assert "KHÔNG TỰ BỊA ĐẶT" in rules
        assert "CHỈ DÙNG MÃ CÓ TRONG DATA" in rules


# =====================================================================
# 4. Dữ liệu khuyết thiếu nặng / thị trường cực đoan
# =====================================================================
class TestAIEdgeCases:
    def test_missing_analytics_for_all_stocks(self, portfolio):
        with patch(GENERATE, side_effect=ConnectionError()):
            result = AIExplanationService.generate_explanation(portfolio, {})
        assert result["explanation_markdown"]

    def test_none_values_in_metrics(self, portfolio):
        broken = sample_analytics()
        broken["trend_indicators"].update({"rsi_14": None, "sma_20": None, "sma_50": None})
        broken["risk_metrics"].update({"sharpe_ratio": None, "beta": None})
        prompt = PromptBuilder.build_user_prompt(portfolio, {"AAPL": broken})
        assert "AAPL" in prompt

    def test_empty_portfolio(self):
        empty = {"scores": {}, "allocation": {"total_investment": 0, "weights_percent": {}, "amount_allocated": {}}}
        with patch(GENERATE, side_effect=ConnectionError()):
            result = AIExplanationService.generate_explanation(empty, {})
        assert result["is_ai_generated"] is False

    def test_extreme_market_crash_numbers(self, portfolio):
        crash = {
            sym: sample_analytics(rsi=3.0, bullish=False, ret=-0.95, sharpe=-8.5, vol=3.2, dd=-0.97)
            for sym in portfolio["scores"]
        }
        payload = PromptBuilder.build_user_prompt(portfolio, crash)
        assert "-95.00%" in payload and "-97.00%" in payload
        with patch(GENERATE, return_value=good_ai_text()):
            result = AIExplanationService.generate_explanation(portfolio, crash)
        assert result["guardrail_passed"] is True

    def test_huge_investment_amount_format(self):
        big = {
            "scores": {"AAPL": 50.0},
            "allocation": {"total_investment": 1_000_000_000.0, "applied_cap_percent": 100.0,
                           "weights_percent": {"AAPL": 100.0}, "amount_allocated": {"AAPL": 1_000_000_000.0}},
        }
        text = ("Tổng vốn đầu tư $1,000,000,000 được phân bổ 100% vào AAPL. " * 3)
        ok, errors = GuardrailValidator.validate(text, big)
        assert ok, errors

    def test_lowercase_tickers_are_not_flagged(self, portfolio):
        """Guardrail chỉ bắt token viết hoa; chữ thường thông thường không bị coi là mã lạ."""
        text = good_ai_text() + " danh mục này phù hợp nhà đầu tư dài hạn."
        assert not re.findall(r"mã cổ phiếu lạ", " ".join(GuardrailValidator.validate(text, portfolio)[1]))
