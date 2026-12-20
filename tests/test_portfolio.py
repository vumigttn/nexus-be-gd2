"""
Test tự động cho Cluster 3 - Chấm điểm & Phân bổ vốn (PortfolioEngineService).
Kiểm tra các ràng buộc tài chính: tổng tỷ trọng = 100%, tổng tiền = vốn đầu tư,
không mã nào vượt trần 35%, điểm số nằm trong [0, 100].
"""
import pytest

from app.services.portfolio_engine import PortfolioEngineService
from tests.helpers import sample_analytics


def assert_allocation_valid(result, total_investment, n_symbols):
    weights = result["weights_percent"]
    amounts = result["amount_allocated"]
    assert len(weights) == n_symbols
    assert sum(weights.values()) == pytest.approx(100.0, abs=0.05)
    assert sum(amounts.values()) == pytest.approx(total_investment, abs=0.05 * n_symbols)
    for sym, pct in weights.items():
        assert pct <= result["applied_cap_percent"] + 0.01, f"{sym} vượt trần cap"
        assert pct >= 0
        # Số tiền = tỷ trọng x tổng vốn
        assert amounts[sym] == pytest.approx(pct / 100 * total_investment, abs=total_investment * 0.0001 + 0.01)


# =====================================================================
# MODULE 3.1 - Scoring
# =====================================================================
class TestStockScoring:
    def test_empty_input_returns_empty(self):
        assert PortfolioEngineService.calculate_stock_scores({}) == {}

    def test_scores_are_between_0_and_100(self):
        data = {
            "A": sample_analytics(rsi=80, bullish=False, ret=-0.3, sharpe=-1, vol=0.6, dd=-0.5),
            "B": sample_analytics(rsi=50, bullish=True, ret=0.4, sharpe=2, vol=0.15, dd=-0.05),
            "C": sample_analytics(rsi=25, bullish=False, ret=0.05, sharpe=0.2, vol=0.3, dd=-0.2),
        }
        scores = PortfolioEngineService.calculate_stock_scores(data)
        assert set(scores) == {"A", "B", "C"}
        assert all(0 <= s <= 100 for s in scores.values())

    def test_best_stock_gets_highest_score(self):
        data = {
            "BAD": sample_analytics(rsi=85, bullish=False, ret=-0.3, sharpe=-1, vol=0.6, dd=-0.5),
            "GOOD": sample_analytics(rsi=50, bullish=True, ret=0.4, sharpe=2, vol=0.15, dd=-0.05),
        }
        scores = PortfolioEngineService.calculate_stock_scores(data)
        assert scores["GOOD"] > scores["BAD"]
        assert scores["GOOD"] == pytest.approx(100.0)
        assert scores["BAD"] == pytest.approx(0.0)

    def test_identical_stocks_get_identical_scores(self):
        data = {s: sample_analytics() for s in ["A", "B", "C"]}
        scores = PortfolioEngineService.calculate_stock_scores(data)
        assert len(set(scores.values())) == 1

    def test_single_stock_does_not_crash(self):
        scores = PortfolioEngineService.calculate_stock_scores({"ONLY": sample_analytics()})
        assert 0 <= scores["ONLY"] <= 100

    def test_lower_risk_scores_higher_when_rest_equal(self):
        data = {"SAFE": sample_analytics(vol=0.1, dd=-0.05), "RISKY": sample_analytics(vol=0.8, dd=-0.7)}
        scores = PortfolioEngineService.calculate_stock_scores(data)
        assert scores["SAFE"] > scores["RISKY"]


# =====================================================================
# MODULE 3.2 - Allocation
# =====================================================================
class TestAllocation:
    def test_weights_sum_to_100_and_respect_cap(self):
        scores = {"A": 90, "B": 70, "C": 50, "D": 30, "E": 10}
        result = PortfolioEngineService.allocate_portfolio(scores, 10000)
        assert result["applied_cap_percent"] == 35.0
        assert_allocation_valid(result, 10000, 5)

    def test_weight_proportional_to_score_when_under_cap(self):
        scores = {"A": 30, "B": 30, "C": 20, "D": 20}
        result = PortfolioEngineService.allocate_portfolio(scores, 10000)
        assert result["weights_percent"] == {"A": 30.0, "B": 30.0, "C": 20.0, "D": 20.0}
        assert result["amount_allocated"]["A"] == 3000.0

    def test_dominant_stock_is_capped_and_excess_redistributed(self):
        scores = {"A": 1000, "B": 10, "C": 10, "D": 10}
        result = PortfolioEngineService.allocate_portfolio(scores, 10000)
        assert result["weights_percent"]["A"] == 35.0
        assert result["weights_percent"]["B"] == pytest.approx(65.0 / 3, abs=0.01)
        assert_allocation_valid(result, 10000, 4)

    def test_cascading_caps(self):
        """Hai mã cùng vượt trần sau khi phân bổ lại phần dư."""
        scores = {"A": 100, "B": 90, "C": 5, "D": 5}
        result = PortfolioEngineService.allocate_portfolio(scores, 10000)
        assert result["weights_percent"]["A"] == 35.0
        assert result["weights_percent"]["B"] == 35.0
        assert_allocation_valid(result, 10000, 4)

    @pytest.mark.parametrize("n, expected_cap", [(1, 100.0), (2, 50.0), (3, 35.0)])
    def test_cap_adjusts_for_small_portfolios(self, n, expected_cap):
        scores = {f"S{i}": 10 + i for i in range(n)}
        result = PortfolioEngineService.allocate_portfolio(scores, 10000)
        assert result["applied_cap_percent"] == expected_cap
        assert_allocation_valid(result, 10000, n)

    def test_all_zero_scores_split_equally(self):
        result = PortfolioEngineService.allocate_portfolio({"A": 0, "B": 0, "C": 0, "D": 0}, 8000)
        assert set(result["weights_percent"].values()) == {25.0}
        assert_allocation_valid(result, 8000, 4)

    def test_some_zero_scores(self):
        result = PortfolioEngineService.allocate_portfolio({"A": 50, "B": 50, "C": 0, "D": 0}, 10000)
        assert_allocation_valid(result, 10000, 4)

    @pytest.mark.parametrize("amount", [1, 999.99, 10000, 1_000_000_000])
    def test_various_investment_amounts(self, amount):
        result = PortfolioEngineService.allocate_portfolio({"A": 80, "B": 60, "C": 40, "D": 20}, amount)
        assert result["total_investment"] == amount
        assert_allocation_valid(result, amount, 4)

    def test_many_stocks(self):
        scores = {f"S{i:02d}": float(i + 1) for i in range(30)}
        assert_allocation_valid(PortfolioEngineService.allocate_portfolio(scores, 50000), 50000, 30)

    @pytest.mark.xfail(reason="BUG: danh mục rỗng trả về key 'weights'/'allocations' thay vì "
                              "'weights_percent'/'amount_allocated' như các trường hợp khác", strict=False)
    def test_empty_portfolio_has_consistent_keys(self):
        result = PortfolioEngineService.allocate_portfolio({}, 10000)
        assert result["weights_percent"] == {}
        assert result["amount_allocated"] == {}
