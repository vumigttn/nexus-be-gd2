from typing import List
from fastapi import APIRouter, Depends, Query, HTTPException
from sqlalchemy.orm import Session

from app.database import SessionLocal
from app.services.cache_service import api_cache, make_cache_key
from app.services.data_cleaner import DataCleanerService, normalize_symbols
from app.services.financial_analytics import StockAnalyticsService

router = APIRouter(prefix="/analytics", tags=["Stock Financial Analytics"])

ANALYTICS_CACHE_TTL = 60.0


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@router.get("/stock-summary")
def get_stock_analytics(
    symbols: List[str] = Query(default=["AAPL", "MSFT", "NVDA", "AMZN"]),
    benchmark_symbol: str = Query(default="AAPL", description="Mã cổ phiếu làm tham chiếu thị trường để tính Beta"),
    days: int = Query(default=252, ge=1, description="Số ngày dữ liệu lịch sử"),
    db: Session = Depends(get_db),
):
    clean_symbols = normalize_symbols(symbols)
    clean_benchmark = benchmark_symbol.strip().upper()
    cache_key = make_cache_key(
        "analytics:stock_summary",
        symbols=sorted(clean_symbols),
        benchmark=clean_benchmark,
        days=days,
    )

    cached = api_cache.get(cache_key)
    if cached is not None:
        return cached

    query_symbols = normalize_symbols(clean_symbols + [clean_benchmark])
    matrix_df = DataCleanerService.get_cleaned_price_matrix(db=db, symbols=query_symbols, limit_days=days)

    if matrix_df.empty:
        raise HTTPException(status_code=404, detail="Không tìm thấy dữ liệu giá trong Database.")

    market_series = matrix_df[clean_benchmark] if clean_benchmark in matrix_df.columns else None

    results = {}
    for symbol in clean_symbols:
        if symbol not in matrix_df.columns:
            continue

        price_series = matrix_df[symbol].dropna()
        try:
            analysis = StockAnalyticsService.analyze_single_stock(
                price_series=price_series,
                market_series=market_series if symbol != clean_benchmark else None,
            )
            results[symbol] = analysis
        except ValueError as e:
            results[symbol] = {"error": str(e)}

    payload = {
        "status": "success",
        "benchmark_used": clean_benchmark,
        "analyzed_stocks_count": len(results),
        "data": results,
    }
    api_cache.set(cache_key, payload, ttl=ANALYTICS_CACHE_TTL)
    return payload
