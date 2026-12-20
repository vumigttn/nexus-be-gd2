from typing import List, Optional
from fastapi import APIRouter, Depends, Query, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from app.database import SessionLocal
from app.models.stock import Stock
from app.services.cache_service import api_cache, make_cache_key
from app.services.data_cleaner import DataCleanerService, normalize_symbols
from app.services.financial_analytics import StockAnalyticsService
from app.services.portfolio_engine import PortfolioEngineService
from app.services.ai_explanation import AIExplanationService

router = APIRouter(prefix="/portfolio", tags=["Scoring & Portfolio Allocation"])

PORTFOLIO_CACHE_TTL = 60.0


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


class OptimizeRequest(BaseModel):
    symbols: List[str] = Field(default=["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL"])
    total_investment: float = Field(default=10000.0, gt=0)
    apply_cap_percent: float = Field(default=35.0, gt=0, le=100)


class HoldingInput(BaseModel):
    symbol: str = Field(..., min_length=1, max_length=30, description="Mã cổ phiếu (tự động chuẩn hóa viết hoa)")
    quantity: float = Field(..., gt=0, description="Số lượng cổ phiếu nắm giữ")
    price: Optional[float] = Field(default=None, gt=0, description="Giá mỗi cổ phiếu ($). Bỏ trống sẽ lấy giá hiện tại từ DB.")


class PortfolioEvaluateRequest(BaseModel):
    holdings: List[HoldingInput] = Field(..., min_length=1, description="Danh sách cổ phiếu đang nắm giữ")
    cap_warning_percent: float = Field(default=35.0, gt=0, le=100, description="Ngưỡng cảnh báo tập trung tỷ trọng (%)")


def _run_optimize_only(payload: OptimizeRequest, db: Session):
    clean_symbols = normalize_symbols(payload.symbols)
    if not clean_symbols:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Danh sách mã cổ phiếu không được rỗng.")

    cache_key = make_cache_key(
        "portfolio:optimize",
        symbols=sorted(clean_symbols),
        total_investment=payload.total_investment,
        cap_percent=payload.apply_cap_percent,
    )
    cached = api_cache.get(cache_key)
    if cached is not None:
        return cached

    matrix_df = DataCleanerService.get_cleaned_price_matrix(db=db, symbols=clean_symbols)
    if matrix_df.empty:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Không tìm thấy dữ liệu giá cho các mã cổ phiếu yêu cầu.")

    analytics_data = {}
    for sym in matrix_df.columns:
        try:
            analytics_data[sym] = StockAnalyticsService.analyze_single_stock(matrix_df[sym].dropna())
        except ValueError:
            continue

    if not analytics_data:
        raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Không đủ dữ liệu lịch sử (>= 50 ngày) để tối ưu danh mục.")

    scores = PortfolioEngineService.calculate_stock_scores(analytics_data)
    allocation = PortfolioEngineService.allocate_portfolio(
        scores=scores,
        total_investment=payload.total_investment,
        cap_percent=payload.apply_cap_percent,
    )

    response = {
        "status": "success",
        "scores": scores,
        "allocation": allocation,
    }
    api_cache.set(cache_key, response, ttl=PORTFOLIO_CACHE_TTL)
    return response


@router.post("/portfolio/optimize", summary="Tối ưu vốn thuần toán học (Không gọi AI)")
def optimize_portfolio_only(payload: OptimizeRequest, db: Session = Depends(get_db)):
    """
    Chỉ thực hiện tính toán chấm điểm và phân bổ vốn theo thuật toán Iterative Cap.
    Có lớp TTL Cache giúp phản hồi cực nhanh cho các truy vấn lặp lại.
    """
    return _run_optimize_only(payload, db)


@router.post("/optimize", summary="Tối ưu vốn thuần toán học (Endpoint chuẩn hóa)")
def optimize_portfolio_clean(payload: OptimizeRequest, db: Session = Depends(get_db)):
    """Alias gọn hơn cho /portfolio/portfolio/optimize."""
    return _run_optimize_only(payload, db)


@router.post("/evaluate", summary="Định giá danh mục nắm giữ & tính tỷ trọng chuẩn (Số lượng × Giá)")
def evaluate_portfolio_holdings(payload: PortfolioEvaluateRequest, db: Session = Depends(get_db)):
    """
    Tính giá trị từng mã (Số lượng × Giá), tổng giá trị danh mục, tỷ trọng (%)
    theo công thức chuẩn, kiểm tra mã trùng lặp và cảnh báo tập trung danh mục (HHI).
    Nếu holding không truyền `price`, hệ thống tự lấy `current_price` từ bảng `stocks`.
    """
    # Xác định các mã cần tra giá hiện tại từ DB trong 1 câu SQL duy nhất
    symbols_needing_price = list({
        h.symbol.strip().upper()
        for h in payload.holdings
        if h.price is None and h.symbol.strip()
    })
    db_prices = {}
    if symbols_needing_price:
        rows = (
            db.query(Stock.symbol, Stock.current_price)
            .filter(Stock.symbol.in_(symbols_needing_price))
            .all()
        )
        db_prices = {
            sym: float(price)
            for sym, price in rows
            if price is not None and float(price) > 0
        }

    resolved_holdings = []
    for h in payload.holdings:
        norm_sym = h.symbol.strip().upper()
        price = h.price if h.price is not None else db_prices.get(norm_sym)
        if price is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Không tìm thấy giá hiện tại trong DB cho mã cổ phiếu: {norm_sym}",
            )
        resolved_holdings.append({
            "symbol": norm_sym,
            "quantity": h.quantity,
            "price": price,
        })

    try:
        evaluation = PortfolioEngineService.evaluate_holdings(
            holdings=resolved_holdings,
            cap_warning_percent=payload.cap_warning_percent,
        )
    except ValueError as ve:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(ve))

    return {"status": "success", **evaluation}


@router.get("/optimize-with-ai")
def optimize_portfolio_with_ai_explanation(
    symbols: List[str] = Query(default=["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL"]),
    investment_amount: float = Query(default=10000.0, gt=0, description="Tổng số tiền đầu tư ($)"),
    db: Session = Depends(get_db),
):
    """
    API Tích hợp toàn diện:
    - Cluster 1: Clean Price Matrix
    - Cluster 2: Technical & Risk Analytics
    - Cluster 3: Stock Scoring & Iterative Reallocation (Cap 35%)
    - Cluster 4: AI Explanation Services với Guardrails & Fallback
    """
    clean_symbols = normalize_symbols(symbols)
    matrix_df = DataCleanerService.get_cleaned_price_matrix(db=db, symbols=clean_symbols, limit_days=252)
    if matrix_df.empty:
        raise HTTPException(status_code=404, detail="Không tìm thấy dữ liệu giá trong hệ thống.")

    analytics_data = {}
    for symbol in matrix_df.columns:
        price_series = matrix_df[symbol].dropna()
        try:
            analytics_data[symbol] = StockAnalyticsService.analyze_single_stock(price_series)
        except Exception:
            continue

    if not analytics_data:
        raise HTTPException(status_code=500, detail="Không đủ dữ liệu để tính toán phân tích chỉ số.")

    stock_scores = PortfolioEngineService.calculate_stock_scores(analytics_data)
    allocation_result = PortfolioEngineService.allocate_portfolio(
        scores=stock_scores,
        total_investment=investment_amount,
    )

    portfolio_data = {
        "scores": stock_scores,
        "allocation": allocation_result,
    }

    ai_result = AIExplanationService.generate_explanation(
        portfolio_data=portfolio_data,
        analytics_data=analytics_data,
    )

    return {
        "status": "success",
        "scores": stock_scores,
        "allocation": allocation_result,
        "ai_explanation": ai_result["explanation_markdown"],
        "ai_metadata": {
            "is_ai_generated": ai_result["is_ai_generated"],
            "guardrail_passed": ai_result["guardrail_passed"],
            "validation_errors": ai_result["validation_errors"],
        },
    }
