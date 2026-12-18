"""
Test tự động cho các API endpoint (gọi HTTP qua FastAPI TestClient, DB là SQLite giả lập).
Kiểm tra status code, cấu trúc JSON trả về cho Frontend, và xử lý input lỗi.
"""
import pytest

from tests.helpers import make_prices

API = "/api/v1"


def test_root_health(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "running" in r.json()["message"]


def test_openapi_docs_available(client):
    assert client.get("/openapi.json").status_code == 200


# =====================================================================
# GET /stocks
# =====================================================================
class TestStocksEndpoint:
    def test_returns_only_valid_stocks(self, client, add_stock):
        add_stock("GOOD", current_price=150.0)
        add_stock("ZERO", current_price=0)
        add_stock("NULL", current_price=None)
        r = client.get(f"{API}/stocks")
        assert r.status_code == 200
        symbols = [s["symbol"] for s in r.json()]
        assert symbols == ["GOOD"]

    def test_response_schema(self, client, add_stock):
        add_stock("AAPL", current_price=185.5, change_amount=2.3, change_percent=1.25)
        item = client.get(f"{API}/stocks").json()[0]
        assert set(item) >= {"id", "symbol", "company_name", "market", "industry",
                             "current_price", "change_amount", "change_percent"}
        assert item["current_price"] == 185.5

    def test_empty_db_returns_empty_list(self, client):
        r = client.get(f"{API}/stocks")
        assert r.status_code == 200
        assert r.json() == []


# =====================================================================
# GET /stocks/analysis
# =====================================================================
class TestStockAnalysisEndpoint:
    def test_analysis_for_valid_symbols(self, client, seeded_db):
        r = client.get(f"{API}/stocks/analysis", params={"symbols": seeded_db})
        assert r.status_code == 200
        body = r.json()
        assert body["total_analyzed"] == 5
        for sym, data in body["stocks"].items():
            assert 0 <= data["score"] <= 100
            assert "risk_metrics" in data["metrics"]

    def test_unknown_symbols_return_400(self, client, seeded_db):
        r = client.get(f"{API}/stocks/analysis", params={"symbols": ["XXXX"]})
        assert r.status_code == 400

    def test_missing_symbols_param_returns_422(self, client):
        assert client.get(f"{API}/stocks/analysis").status_code == 422

    def test_new_listing_with_little_history_does_not_break_others(self, client, seeded_db, add_stock):
        """Mã mới niêm yết chỉ có 20 ngày giá không được làm hỏng kết quả của các mã khác."""
        add_stock("NEWIPO", make_prices(20, seed=99))
        r = client.get(f"{API}/stocks/analysis", params={"symbols": ["AAPL", "NEWIPO"]})
        assert r.status_code == 200
        assert "AAPL" in r.json()["stocks"]


# =====================================================================
# POST /portfolio/allocate
# =====================================================================
class TestAllocateEndpoint:
    def test_full_pipeline_with_ai_fallback(self, client, seeded_db):
        r = client.post(f"{API}/portfolio/allocate", json={"symbols": seeded_db, "total_investment": 10000})
        assert r.status_code == 200
        body = r.json()
        weights = body["allocation"]["weights_percent"]
        amounts = body["allocation"]["amount_allocated"]
        assert sum(weights.values()) == pytest.approx(100, abs=0.05)
        assert sum(amounts.values()) == pytest.approx(10000, abs=0.1)
        assert max(weights.values()) <= 35.0
        assert body["ai_explanation"]
        assert body["ai_metadata"]["is_ai_generated"] is False  # không có API key trong CI

    @pytest.mark.parametrize("amount", [0, -100])
    def test_rejects_non_positive_investment(self, client, seeded_db, amount):
        r = client.post(f"{API}/portfolio/allocate", json={"symbols": seeded_db, "total_investment": amount})
        assert r.status_code == 422

    def test_rejects_missing_fields(self, client):
        assert client.post(f"{API}/portfolio/allocate", json={"symbols": ["AAPL"]}).status_code == 422
        assert client.post(f"{API}/portfolio/allocate", json={"total_investment": 100}).status_code == 422

    def test_unknown_symbols_return_400(self, client, seeded_db):
        r = client.post(f"{API}/portfolio/allocate", json={"symbols": ["XXXX"], "total_investment": 1000})
        assert r.status_code == 400

    def test_duplicate_symbols_are_not_double_counted(self, client, seeded_db):
        r = client.post(f"{API}/portfolio/allocate",
                        json={"symbols": ["AAPL", "AAPL", "MSFT", "NVDA"], "total_investment": 9000})
        assert r.status_code == 200
        weights = r.json()["allocation"]["weights_percent"]
        assert sorted(weights) == ["AAPL", "MSFT", "NVDA"]
        assert sum(weights.values()) == pytest.approx(100, abs=0.05)

    @pytest.mark.xfail(reason="Yêu cầu GĐ2: chưa chuẩn hóa input (mã chữ thường / có khoảng trắng)", strict=False)
    def test_symbols_are_normalized(self, client, seeded_db):
        r = client.post(f"{API}/portfolio/allocate",
                        json={"symbols": ["aapl", " msft ", "Nvda"], "total_investment": 9000})
        assert r.status_code == 200
        assert sorted(r.json()["allocation"]["weights_percent"]) == ["AAPL", "MSFT", "NVDA"]


# =====================================================================
# GET /portfolio/optimize-with-ai  &  POST /portfolio/portfolio/optimize
# =====================================================================
class TestOptimizeEndpoints:
    def test_optimize_with_ai(self, client, seeded_db):
        r = client.get(f"{API}/portfolio/optimize-with-ai",
                       params={"symbols": seeded_db, "investment_amount": 20000})
        assert r.status_code == 200
        body = r.json()
        assert sum(body["allocation"]["amount_allocated"].values()) == pytest.approx(20000, abs=0.1)
        assert set(body["ai_metadata"]) == {"is_ai_generated", "guardrail_passed", "validation_errors"}

    def test_optimize_with_ai_no_data_returns_404(self, client):
        r = client.get(f"{API}/portfolio/optimize-with-ai", params={"symbols": ["XXXX"]})
        assert r.status_code == 404

    def test_optimize_without_ai(self, client, seeded_db):
        r = client.post(f"{API}/portfolio/portfolio/optimize",
                        json={"symbols": seeded_db, "total_investment": 5000})
        assert r.status_code == 200
        assert sum(r.json()["allocation"]["weights_percent"].values()) == pytest.approx(100, abs=0.05)

    @pytest.mark.xfail(reason="BUG: /portfolio/portfolio/optimize không kiểm tra dữ liệu rỗng "
                              "-> trả 200 với danh mục trống thay vì 404", strict=False)
    def test_optimize_without_ai_unknown_symbol(self, client, seeded_db):
        r = client.post(f"{API}/portfolio/portfolio/optimize", json={"symbols": ["XXXX"], "total_investment": 5000})
        assert r.status_code == 404


# =====================================================================
# GET /analytics/stock-summary
# =====================================================================
class TestAnalyticsEndpoint:
    def test_stock_summary(self, client, seeded_db):
        r = client.get(f"{API}/analytics/stock-summary",
                       params={"symbols": ["MSFT", "NVDA"], "benchmark_symbol": "AAPL"})
        assert r.status_code == 200
        body = r.json()
        assert body["benchmark_used"] == "AAPL"
        assert body["analyzed_stocks_count"] == 2
        assert set(body["data"]) == {"MSFT", "NVDA"}

    def test_stock_summary_no_data_returns_404(self, client):
        r = client.get(f"{API}/analytics/stock-summary", params={"symbols": ["XXXX"], "benchmark_symbol": "YYYY"})
        assert r.status_code == 404

    def test_short_history_returns_error_not_crash(self, client, seeded_db):
        r = client.get(f"{API}/analytics/stock-summary", params={"symbols": ["AAPL"], "days": 30})
        assert r.status_code == 200
        assert "error" in r.json()["data"]["AAPL"]


# =====================================================================
# Data pipeline
# =====================================================================
class TestDataPipelineEndpoints:
    def test_health_unhealthy_when_no_prices(self, client):
        r = client.get(f"{API}/data-pipeline/data-pipeline/health")
        assert r.status_code == 200
        assert r.json()["status"] == "unhealthy"

    def test_health_healthy_with_prices(self, client, seeded_db):
        body = client.get(f"{API}/data-pipeline/data-pipeline/health").json()
        assert body["status"] == "healthy"
        assert body["total_records"] == 5 * 260

    def test_cleaned_price_matrix(self, client, seeded_db):
        r = client.get(f"{API}/data-pipeline/cleaned-price-matrix", params={"symbols": ["AAPL", "MSFT"], "days": 30})
        assert r.status_code == 200
        body = r.json()
        assert body["trading_days_count"] == 30
        assert sorted(body["symbols"]) == ["AAPL", "MSFT"]

    def test_cleaned_price_matrix_404(self, client):
        r = client.get(f"{API}/data-pipeline/cleaned-price-matrix", params={"symbols": ["XXXX"]})
        assert r.status_code == 404

    def test_portfolio_inputs(self, client, seeded_db):
        r = client.get(f"{API}/data-pipeline/portfolio-inputs", params={"symbols": seeded_db})
        assert r.status_code == 200
        body = r.json()
        cov = body["covariance_matrix"]
        assert set(cov) == set(seeded_db)
        assert cov["AAPL"]["MSFT"] == pytest.approx(cov["MSFT"]["AAPL"])

    @pytest.mark.xfail(reason="BUG: mã có giá đi ngang (std=0) sinh NaN trong correlation -> lỗi JSON 500", strict=False)
    def test_portfolio_inputs_with_flat_price_stock(self, client, seeded_db, add_stock):
        add_stock("FLAT", [100.0] * 260)
        r = client.get(f"{API}/data-pipeline/portfolio-inputs", params={"symbols": ["AAPL", "FLAT"]})
        assert r.status_code == 200
