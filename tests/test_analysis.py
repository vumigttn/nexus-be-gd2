"""
Test tự động cho phần phân tích chỉ số (Cluster 1 & 2):
- DataCleanerService: lấy giá từ DB, làm sạch giá lỗi / ngày thiếu.
- PortfolioPreprocessingService: returns, covariance, correlation.
- StockAnalyticsService: Return, RSI, MACD, Volatility, Max Drawdown, Sharpe, Beta.
Bao gồm các kịch bản biên: dữ liệu thiếu nặng, giá <= 0, thị trường sập, giá đi ngang.
"""
import math

import numpy as np
import pandas as pd
import pytest

from app.services.data_cleaner import DataCleanerService
from app.services.financial_analytics import StockAnalyticsService
from app.services.portfolio_preprocessing import PortfolioPreprocessingService
from tests.helpers import make_prices, make_series


# =====================================================================
# DataCleanerService
# =====================================================================
class TestDataCleaner:
    def test_builds_matrix_with_one_column_per_symbol(self, db_session, seeded_db):
        matrix = DataCleanerService.get_cleaned_price_matrix(db_session, seeded_db)
        assert sorted(matrix.columns) == sorted(seeded_db)
        assert len(matrix) == 252  # mặc định chỉ lấy 252 ngày gần nhất
        assert matrix.index.is_monotonic_increasing
        assert not matrix.isna().any().any()

    def test_limit_days_is_respected(self, db_session, seeded_db):
        matrix = DataCleanerService.get_cleaned_price_matrix(db_session, seeded_db, limit_days=60)
        assert len(matrix) == 60

    def test_unknown_symbols_return_empty(self, db_session, seeded_db):
        assert DataCleanerService.get_cleaned_price_matrix(db_session, ["XXXX", "YYYY"]).empty

    def test_stock_without_history_returns_empty(self, db_session, add_stock):
        add_stock("EMPTY", prices=[])
        assert DataCleanerService.get_cleaned_price_matrix(db_session, ["EMPTY"]).empty

    def test_zero_and_negative_prices_are_replaced(self, db_session, add_stock):
        prices = make_prices(100, seed=3)
        prices[10] = 0
        prices[20] = -5
        add_stock("BAD", prices)
        matrix = DataCleanerService.get_cleaned_price_matrix(db_session, ["BAD"])
        assert (matrix["BAD"] > 0).all()
        assert matrix["BAD"].iloc[10] == pytest.approx(prices[9])  # forward fill từ ngày trước

    def test_heavy_missing_data_is_filled(self, db_session, add_stock):
        """Mã SPARSE thiếu ~70% số ngày so với mã FULL -> ma trận vẫn đầy đủ, không NaN."""
        full = make_prices(200, seed=4)
        sparse = [p if i % 10 < 3 else None for i, p in enumerate(make_prices(200, seed=5))]
        add_stock("FULL", full)
        add_stock("SPARSE", sparse)
        matrix = DataCleanerService.get_cleaned_price_matrix(db_session, ["FULL", "SPARSE"])
        assert len(matrix) == 200
        assert not matrix.isna().any().any()

    def test_missing_first_days_are_back_filled(self, db_session, add_stock):
        add_stock("A", make_prices(100, seed=6))
        add_stock("LATE", [None] * 5 + make_prices(95, seed=7))
        matrix = DataCleanerService.get_cleaned_price_matrix(db_session, ["A", "LATE"])
        assert not matrix["LATE"].isna().any()


# =====================================================================
# PortfolioPreprocessingService
# =====================================================================
class TestPreprocessing:
    def _matrix(self):
        return pd.DataFrame(
            {"A": make_prices(100, seed=1), "B": make_prices(100, seed=2), "C": make_prices(100, seed=3)},
            index=pd.date_range("2025-01-01", periods=100),
        )

    def test_rejects_empty_or_single_row(self):
        with pytest.raises(ValueError):
            PortfolioPreprocessingService.process_price_matrix(pd.DataFrame())
        with pytest.raises(ValueError):
            PortfolioPreprocessingService.process_price_matrix(pd.DataFrame({"A": [100.0]}))

    def test_covariance_matrix_is_symmetric_and_positive_diagonal(self):
        cov = PortfolioPreprocessingService.process_price_matrix(self._matrix())["annualized_cov_matrix"]
        assert np.allclose(cov.values, cov.values.T)
        assert (np.diag(cov.values) > 0).all()

    def test_correlation_is_bounded_with_unit_diagonal(self):
        corr = PortfolioPreprocessingService.process_price_matrix(self._matrix())["correlation_matrix"]
        assert np.allclose(np.diag(corr.values), 1.0)
        assert ((corr.values >= -1.0001) & (corr.values <= 1.0001)).all()

    def test_annualization_uses_252_days(self):
        m = self._matrix()
        out = PortfolioPreprocessingService.process_price_matrix(m)
        daily = m.pct_change().dropna()
        assert out["annualized_returns"]["A"] == pytest.approx(daily["A"].mean() * 252)
        assert out["annualized_volatility"]["A"] == pytest.approx(daily["A"].std() * math.sqrt(252))


# =====================================================================
# StockAnalyticsService
# =====================================================================
class TestStockAnalytics:
    def test_requires_at_least_50_days(self):
        with pytest.raises(ValueError):
            StockAnalyticsService.analyze_single_stock(make_series(make_prices(49)))

    def test_output_structure(self):
        out = StockAnalyticsService.analyze_single_stock(make_series(make_prices(260)))
        assert set(out) == {"performance", "trend_indicators", "risk_metrics"}
        assert set(out["risk_metrics"]) == {"annual_volatility", "max_drawdown", "sharpe_ratio", "beta"}

    def test_total_return_formula(self):
        prices = [100.0] * 30 + [150.0] * 30
        out = StockAnalyticsService.calculate_performance(make_series(prices))
        assert out["total_return_1y"] == pytest.approx(0.5)

    def test_rsi_always_between_0_and_100(self):
        for seed in range(10):
            rsi = StockAnalyticsService.calculate_trend_indicators(make_series(make_prices(260, seed=seed)))["rsi_14"]
            assert 0 <= rsi <= 100

    def test_strong_uptrend_is_overbought_and_bullish(self):
        prices = [100 * 1.02 ** i for i in range(100)]  # tăng tốc đều 2%/phiên
        trend = StockAnalyticsService.calculate_trend_indicators(make_series(prices))
        assert trend["rsi_status"] == "OVERBOUGHT"
        assert trend["macd"]["is_bullish"] is True

    def test_strong_downtrend_is_oversold(self):
        prices = [300 - i * 1.5 - (i % 3) for i in range(100)]
        trend = StockAnalyticsService.calculate_trend_indicators(make_series(prices))
        assert trend["rsi_status"] == "OVERSOLD"

    def test_flat_price_does_not_crash(self):
        """Giá đi ngang tuyệt đối: volatility = 0, Sharpe = 0, RSI mặc định 50."""
        out = StockAnalyticsService.analyze_single_stock(make_series([100.0] * 100))
        assert out["risk_metrics"]["annual_volatility"] == 0
        assert out["risk_metrics"]["sharpe_ratio"] == 0
        assert out["trend_indicators"]["rsi_14"] == 50.0

    def test_market_crash_max_drawdown(self):
        """Thị trường sập 60% trong 1 phiên."""
        prices = [100.0] * 60 + [40.0] * 60
        risk = StockAnalyticsService.calculate_risk_metrics(make_series(prices))
        assert risk["max_drawdown"] == pytest.approx(-0.6)

    def test_max_drawdown_never_positive(self):
        for seed in range(10):
            risk = StockAnalyticsService.calculate_risk_metrics(make_series(make_prices(260, seed=seed)))
            assert risk["max_drawdown"] <= 0

    def test_extreme_volatility_metrics_stay_finite(self):
        prices = make_prices(260, vol=0.25, seed=11)
        out = StockAnalyticsService.analyze_single_stock(make_series(prices))
        for value in out["risk_metrics"].values():
            assert math.isfinite(value)

    def test_beta_default_is_one_without_market(self):
        risk = StockAnalyticsService.calculate_risk_metrics(make_series(make_prices(100)))
        assert risk["beta"] == 1.0

    def test_beta_against_itself_is_one(self):
        s = make_series(make_prices(200, seed=8))
        assert StockAnalyticsService.calculate_risk_metrics(s, market_series=s)["beta"] == pytest.approx(1.0)

    def test_beta_of_double_leveraged_stock_is_two(self):
        market = make_series(make_prices(200, seed=9))
        stock = 100 * (1 + market.pct_change().fillna(0) * 2).cumprod()
        beta = StockAnalyticsService.calculate_risk_metrics(stock, market_series=market)["beta"]
        assert beta == pytest.approx(2.0, abs=0.01)
