"""
Cấu hình chung cho bộ test tự động của Nexus Backend.

- Không cần PostgreSQL: dùng SQLite in-memory thay thế.
- Không gọi Gemini thật: xóa API key, tắt thời gian chờ retry.
- Có sẵn các hàm sinh dữ liệu giá giả lập (bình thường, sập mạnh, đi ngang, thiếu dữ liệu).
"""
import os
import sys
from datetime import timedelta
from pathlib import Path

# Phải đặt biến môi trường TRƯỚC khi import app (app.config đọc env lúc import)
os.environ["DATABASE_URL"] = "sqlite://"
os.environ.pop("GEMINI_API_KEY", None)
os.environ.pop("OPENAI_API_KEY", None)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool
from tenacity import wait_none

from app.database import Base
from app.models.stock import Stock, StockPriceHistory
from app.services.ai_explanation import LLMClientWrapper
from tests.helpers import START_DATE, make_prices


# ---------------------------------------------------------------------
# Database SQLite in-memory
# ---------------------------------------------------------------------
@pytest.fixture
def db_session():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    session = TestingSession()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


@pytest.fixture
def add_stock(db_session):
    """Thêm 1 mã cổ phiếu + lịch sử giá vào DB test. prices có thể chứa None (ngày thiếu dữ liệu)."""

    def _add(symbol, prices=None, current_price=100.0, change_amount=1.0, change_percent=1.0):
        stock = Stock(
            symbol=symbol,
            company_name=f"{symbol} Corp",
            market="NASDAQ",
            industry="Technology",
            current_price=current_price,
            change_amount=change_amount,
            change_percent=change_percent,
        )
        db_session.add(stock)
        db_session.flush()
        for i, p in enumerate(prices or []):
            if p is None:
                continue  # Mô phỏng ngày không có bản ghi giá
            db_session.add(
                StockPriceHistory(
                    stock_id=stock.id,
                    date=START_DATE + timedelta(days=i),
                    open_price=p, high_price=p, low_price=p, close_price=p,
                    volume=1000,
                )
            )
        db_session.commit()
        return stock

    return _add


@pytest.fixture
def seeded_db(add_stock):
    """Danh mục chuẩn 5 mã, mỗi mã 260 ngày giá."""
    for i, sym in enumerate(["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL"]):
        add_stock(sym, make_prices(seed=i + 1, drift=0.0003 * (i + 1)))
    return ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL"]


# ---------------------------------------------------------------------
# FastAPI client (thay get_db của mọi router bằng DB test)
# ---------------------------------------------------------------------
@pytest.fixture
def client(db_session):
    from app import database
    from app.api.v1.endpoints import analytics, data_pipeline, portfolio, portfolio_api
    from app.main import app

    def override_get_db():
        yield db_session

    deps = [database.get_db, analytics.get_db, data_pipeline.get_db, portfolio.get_db, portfolio_api.get_db]
    for dep in deps:
        app.dependency_overrides[dep] = override_get_db
    # Không dùng "with TestClient" để không khởi động APScheduler
    yield TestClient(app)
    app.dependency_overrides.clear()


# ---------------------------------------------------------------------
# Chặn mọi lời gọi AI thật + bỏ thời gian chờ retry + reset cache mỗi test
# ---------------------------------------------------------------------
@pytest.fixture(autouse=True)
def no_real_ai(monkeypatch):
    from app.services.cache_service import api_cache

    api_cache.clear()
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(LLMClientWrapper.generate_text_with_retry.retry, "wait", wait_none())
    yield
    api_cache.clear()
