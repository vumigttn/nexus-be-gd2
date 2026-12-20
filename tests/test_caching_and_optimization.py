"""
Test tự động cho phần Nhóm 2 (Backend, Database & Business Logic):
- Cơ chế TTL + LRU Caching (TTLCache & API endpoints /cache/stats, /cache/clear).
- Tối ưu SQL/PostgreSQL (indexes, single-query aggregation trên /stocks/overview & /data-pipeline/health).
- API chuyên sâu danh mục đầu tư: /portfolio/evaluate (Số lượng x Giá), chống trùng mã,
  chuẩn hóa input, và /portfolio/optimize với custom cap.
"""
import time
import pytest
from sqlalchemy import inspect

from app.models.stock import Stock, StockPriceHistory
from app.services.cache_service import TTLCache, api_cache, make_cache_key
from app.services.portfolio_engine import PortfolioEngineService

API = "/api/v1"


# =====================================================================
# 1. Unit tests cho TTLCache
# =====================================================================
class TestTTLCache:
    def test_set_get_and_stats(self):
        cache = TTLCache(default_ttl=10.0, max_size=4)
        assert cache.get("missing") is None
        cache.set("k1", {"value": 42})
        assert cache.get("k1") == {"value": 42}

        stats = cache.get_stats()
        assert stats["hits"] == 1
        assert stats["misses"] == 1
        assert stats["hit_rate_percent"] == 50.0
        assert stats["size"] == 1

    def test_returns_deep_copy_so_caller_mutation_is_safe(self):
        cache = TTLCache(default_ttl=10.0, max_size=4)
        cache.set("k", {"items": [1, 2]})
        out = cache.get("k")
        out["items"].append(999)
        assert cache.get("k") == {"items": [1, 2]}

    def test_ttl_expiration(self):
        cache = TTLCache(default_ttl=0.05, max_size=4)
        cache.set("short", "hello")
        assert cache.get("short") == "hello"
        time.sleep(0.08)
        assert cache.get("short") is None

    def test_lru_eviction(self):
        cache = TTLCache(default_ttl=10.0, max_size=2)
        cache.set("a", 1)
        cache.set("b", 2)
        assert cache.get("a") == 1  # 'a' trở thành mới dùng nhất -> 'b' bị đẩy ra
        cache.set("c", 3)
        assert cache.get("b") is None
        assert cache.get("a") == 1
        assert cache.get("c") == 3
        assert cache.get_stats()["evictions"] == 1

    def test_invalidate_by_prefix(self):
        cache = TTLCache(default_ttl=10.0, max_size=10)
        cache.set("stocks:a", 1)
        cache.set("stocks:b", 2)
        cache.set("analytics:a", 3)

        removed = cache.invalidate("stocks:")
        assert removed == 2
        assert cache.get("stocks:a") is None
        assert cache.get("analytics:a") == 3

    def test_make_cache_key_is_order_independent_for_kwargs(self):
        k1 = make_cache_key("ns", a=1, b=2)
        k2 = make_cache_key("ns", b=2, a=1)
        assert k1 == k2


# =====================================================================
# 2. Caching integration trên API + endpoints /cache/stats & /cache/clear
# =====================================================================
class TestApiCaching:
    def test_overview_uses_cache_and_tracks_hit_miss(self, client, seeded_db):
        r1 = client.get(f"{API}/stocks/overview")
        assert r1.status_code == 200
        assert r1.json()["total"] == 5

        stats_after_first = client.get(f"{API}/cache/stats").json()["cache"]
        assert stats_after_first["misses"] == 1
        assert stats_after_first["hits"] == 0

        r2 = client.get(f"{API}/stocks/overview")
        assert r2.status_code == 200
        assert r2.json() == r1.json()

        stats_after_second = client.get(f"{API}/cache/stats").json()["cache"]
        assert stats_after_second["hits"] == 1
        assert stats_after_second["hit_rate_percent"] == 50.0

    def test_analytics_and_optimize_cache_hit_regardless_of_symbol_order(self, client, seeded_db):
        r1 = client.get(f"{API}/analytics/stock-summary", params={"symbols": ["MSFT", "AAPL"]})
        r2 = client.get(f"{API}/analytics/stock-summary", params={"symbols": ["aapl", " msft "]})
        assert r1.status_code == 200 and r2.status_code == 200
        assert api_cache.get_stats()["hits"] >= 1

        o1 = client.post(f"{API}/portfolio/optimize", json={"symbols": ["AAPL", "MSFT", "NVDA"], "total_investment": 10000})
        o2 = client.post(f"{API}/portfolio/optimize", json={"symbols": ["nvda", "aapl", "msft"], "total_investment": 10000})
        assert o1.status_code == 200 and o2.status_code == 200
        assert o1.json() == o2.json()
        assert api_cache.get_stats()["hits"] >= 2

    def test_cache_clear_endpoint_by_prefix_and_all(self, client, seeded_db):
        client.get(f"{API}/stocks/overview")
        client.get(f"{API}/stocks/paginated")
        client.get(f"{API}/analytics/stock-summary", params={"symbols": ["AAPL", "MSFT"]})

        clear_stocks = client.post(f"{API}/cache/clear", params={"prefix": "stocks:"})
        assert clear_stocks.status_code == 200
        assert clear_stocks.json()["removed_entries"] == 2

        clear_all = client.post(f"{API}/cache/clear")
        assert clear_all.status_code == 200
        assert client.get(f"{API}/cache/stats").json()["cache"]["size"] == 0


# =====================================================================
# 3. Database Indexes & SQL Query Optimization
# =====================================================================
class TestDatabaseOptimization:
    def test_expected_indexes_exist_on_tables(self, db_session):
        inspector = inspect(db_session.bind)
        stock_indexes = {idx["name"] for idx in inspector.get_indexes(Stock.__tablename__)}
        history_indexes = {idx["name"] for idx in inspector.get_indexes(StockPriceHistory.__tablename__)}

        assert "ix_stocks_industry_change_pct" in stock_indexes
        assert "ix_stock_price_history_stock_date" in history_indexes

    def test_overview_single_aggregation_counts_accurately(self, client, add_stock):
        add_stock("UP1", current_price=100, change_amount=5, change_percent=5.0)
        add_stock("UP2", current_price=120, change_amount=2, change_percent=1.5)
        add_stock("DOWN1", current_price=80, change_amount=-4, change_percent=-4.8)
        add_stock("FLAT1", current_price=50, change_amount=0, change_percent=0.0)
        add_stock("INVALID", current_price=0, change_amount=0, change_percent=0.0)

        body = client.get(f"{API}/stocks/overview").json()
        assert body["total"] == 4
        assert body["gainers"] == 2
        assert body["losers"] == 1
        assert body["unchanged"] == 1
        assert body["top_gainer"]["symbol"] == "UP1"
        assert body["top_loser"]["symbol"] == "DOWN1"

    def test_overview_handles_empty_database(self, client):
        body = client.get(f"{API}/stocks/overview").json()
        assert body == {
            "total": 0,
            "gainers": 0,
            "losers": 0,
            "unchanged": 0,
            "top_gainer": None,
            "top_loser": None,
            "industries": [],
        }

    def test_paginated_stocks_filtering_and_sorting(self, client, add_stock):
        add_stock("AAPL", current_price=200, change_amount=2, change_percent=1.0)
        add_stock("NVDA", current_price=140, change_amount=6, change_percent=4.5)
        add_stock("TSLA", current_price=250, change_amount=-10, change_percent=-3.8)

        r = client.get(
            f"{API}/stocks/paginated",
            params={"movement": "gainers", "sort_by": "change_percent", "order": "desc", "page_size": 5},
        )
        assert r.status_code == 200
        items = r.json()["items"]
        assert [i["symbol"] for i in items] == ["NVDA", "AAPL"]


# =====================================================================
# 4. API chuyên sâu danh mục: /portfolio/evaluate & /portfolio/optimize
# =====================================================================
class TestAdvancedPortfolioApis:
    def test_evaluate_weights_by_quantity_times_price(self, client):
        """10 CP A giá 100 (= 1000) và 10 CP B giá 300 (= 3000) -> A = 25%, B = 75%."""
        r = client.post(
            f"{API}/portfolio/evaluate",
            json={
                "holdings": [
                    {"symbol": " aapl ", "quantity": 10, "price": 100},
                    {"symbol": "msft", "quantity": 10, "price": 300},
                ]
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert body["total_value"] == 4000.0
        assert body["weights_percent"] == {"AAPL": 25.0, "MSFT": 75.0}
        assert body["concentration_warnings"] == ["MSFT"]
        assert body["hhi_index"] == pytest.approx(0.25**2 + 0.75**2, abs=0.001)

    def test_evaluate_fetches_live_price_from_db_when_price_omitted(self, client, add_stock):
        add_stock("AAPL", current_price=200.0)
        add_stock("MSFT", current_price=400.0)

        r = client.post(
            f"{API}/portfolio/evaluate",
            json={
                "holdings": [
                    {"symbol": "aapl", "quantity": 2},   # 400 -> 50%
                    {"symbol": "MSFT", "quantity": 1},   # 400 -> 50%
                ],
                "cap_warning_percent": 55.0,
            },
        )
        assert r.status_code == 200
        body = r.json()
        assert body["total_value"] == 800.0
        assert body["weights_percent"] == {"AAPL": 50.0, "MSFT": 50.0}
        assert body["concentration_warnings"] == []

    def test_evaluate_rejects_duplicate_symbols(self, client):
        r = client.post(
            f"{API}/portfolio/evaluate",
            json={
                "holdings": [
                    {"symbol": "AAPL", "quantity": 5, "price": 100},
                    {"symbol": " aapl ", "quantity": 3, "price": 100},
                ]
            },
        )
        assert r.status_code == 400
        assert "trùng lặp" in r.json()["detail"]

    def test_evaluate_unknown_symbol_without_price_returns_404(self, client):
        r = client.post(
            f"{API}/portfolio/evaluate",
            json={"holdings": [{"symbol": "NOPE", "quantity": 5}]},
        )
        assert r.status_code == 404

    def test_optimize_honors_custom_cap_percent(self, client, seeded_db):
        r = client.post(
            f"{API}/portfolio/optimize",
            json={"symbols": seeded_db, "total_investment": 10000, "apply_cap_percent": 25.0},
        )
        assert r.status_code == 200
        alloc = r.json()["allocation"]
        assert alloc["applied_cap_percent"] == 25.0
        assert max(alloc["weights_percent"].values()) <= 25.01
        assert sum(alloc["weights_percent"].values()) == pytest.approx(100.0, abs=0.05)

    def test_allocate_portfolio_invalid_cap_raises(self):
        with pytest.raises(ValueError):
            PortfolioEngineService.allocate_portfolio({"AAPL": 80}, 10000, cap_percent=0)
        with pytest.raises(ValueError):
            PortfolioEngineService.allocate_portfolio({"AAPL": 80}, 10000, cap_percent=120)
