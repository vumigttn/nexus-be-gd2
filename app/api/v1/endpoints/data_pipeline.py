import math
from typing import List
from fastapi import APIRouter, Depends, Query, HTTPException
import numpy as np
from sqlalchemy import func
from sqlalchemy.orm import Session

from app.database import SessionLocal
from app.services.cache_service import api_cache, make_cache_key
from app.services.data_cleaner import DataCleanerService, normalize_symbols
from app.services.portfolio_preprocessing import PortfolioPreprocessingService
from app.models.stock import StockPriceHistory

router = APIRouter(prefix="/data-pipeline", tags=["Data Preprocessing"])

PIPELINE_CACHE_TTL = 60.0


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def _sanitize_nested(obj):
    """Thay thế NaN / Inf thành 0.0 để đảm bảo JSON luôn hợp lệ (ví dụ mã giá đi ngang std=0)."""
    if isinstance(obj, dict):
        return {k: _sanitize_nested(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_nested(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return 0.0 if (math.isnan(val) or math.isinf(val)) else val
    return obj


@router.get("/data-pipeline/health", summary="Kiểm tra độ tươi của dữ liệu giá (Data Freshness)")
def check_data_health(db: Session = Depends(get_db)):
    """
    Kiểm tra xem dữ liệu giá cổ phiếu trong Database có được cập nhật mới nhất không.
    Tối ưu chỉ dùng 1 câu SQL tổng hợp (MAX date + COUNT) thay vì tải nguyên dòng ORM.
    """
    latest_date, total_records = db.query(
        func.max(StockPriceHistory.date),
        func.count(StockPriceHistory.id),
    ).one()

    if not latest_date or not total_records:
        return {"status": "unhealthy", "message": "Chưa có dữ liệu giá trong Database."}

    return {
        "status": "healthy",
        "latest_price_date": latest_date.strftime("%Y-%m-%d"),
        "total_records": int(total_records),
    }


@router.get("/cleaned-price-matrix")
def get_price_matrix(
    symbols: List[str] = Query(default=["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL"]),
    days: int = Query(default=252, ge=1, description="Số ngày giao dịch cần lấy"),
    db: Session = Depends(get_db),
):
    """API lấy Cleaned Price Matrix đã qua xử lý từ Database."""
    clean_symbols = normalize_symbols(symbols)
    matrix_df = DataCleanerService.get_cleaned_price_matrix(db=db, symbols=clean_symbols, limit_days=days)

    if matrix_df.empty:
        raise HTTPException(status_code=404, detail="Không thể tạo Price Matrix từ dữ liệu DB.")

    return {
        "status": "success",
        "trading_days_count": len(matrix_df),
        "symbols": list(matrix_df.columns),
        "data": matrix_df.reset_index().to_dict(orient="records"),
    }


@router.get("/portfolio-inputs")
def get_portfolio_inputs(
    symbols: List[str] = Query(default=["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL"]),
    days: int = Query(default=252, ge=2, description="Số ngày giao dịch cần lấy"),
    db: Session = Depends(get_db),
):
    """
    API Preprocessing hoàn chỉnh cho Cluster 2 (Optimization Engine).
    Trả về Lợi nhuận kỳ vọng (Expected Returns) và Ma trận rủi ro (Covariance Matrix).
    """
    clean_symbols = normalize_symbols(symbols)
    cache_key = make_cache_key(
        "pipeline:portfolio_inputs",
        symbols=sorted(clean_symbols),
        days=days,
    )

    cached = api_cache.get(cache_key)
    if cached is not None:
        return cached

    matrix_df = DataCleanerService.get_cleaned_price_matrix(db=db, symbols=clean_symbols, limit_days=days)
    if matrix_df.empty:
        raise HTTPException(status_code=404, detail="Không tìm thấy dữ liệu giá phù hợp trong DB.")

    processed_data = PortfolioPreprocessingService.process_price_matrix(matrix_df)

    payload = _sanitize_nested({
        "status": "success",
        "symbols": list(matrix_df.columns),
        "trading_days": len(matrix_df),
        "expected_returns_annual": (processed_data["annualized_returns"] * 100).round(2).to_dict(),
        "volatility_annual": (processed_data["annualized_volatility"] * 100).round(2).to_dict(),
        "covariance_matrix": processed_data["annualized_cov_matrix"].round(6).to_dict(),
        "correlation_matrix": processed_data["correlation_matrix"].round(4).to_dict(),
    })

    api_cache.set(cache_key, payload, ttl=PIPELINE_CACHE_TTL)
    return payload
