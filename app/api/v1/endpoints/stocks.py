from typing import List, Literal, Optional
import math

from fastapi import APIRouter, Depends, Query
from sqlalchemy import and_, func, or_
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.stock import Stock
from app.schemas.stock import StockResponse

router = APIRouter(
    prefix="/stocks",
    tags=["Stocks"]
)

@router.get("", response_model=List[StockResponse])
def get_all_stocks(db: Session = Depends(get_db)):
    """
    Lấy danh sách cổ phiếu hợp lệ (Đã có đủ current_price, change_amount, change_percent 
    và giá trị phải khác 0 / khác None).
    """
    stocks = (
        db.query(Stock)
        .filter(
            # 1. Kiểm tra không bị None (Null)
            Stock.current_price.isnot(None),
            Stock.change_amount.isnot(None),
            Stock.change_percent.isnot(None),
            # 2. Bỏ các mã có giá bằng 0 (chưa đồng bộ dữ liệu)
            Stock.current_price > 0
        )
        .all()
    )
    return stocks
    # Điều kiện cổ phiếu hợp lệ (giống endpoint GET "" ở trên)
VALID_STOCK = and_(
    Stock.current_price.isnot(None),
    Stock.change_amount.isnot(None),
    Stock.change_percent.isnot(None),
    Stock.current_price > 0,
)

SORT_COLUMNS = {
    "symbol": Stock.symbol,
    "current_price": Stock.current_price,
    "change_percent": Stock.change_percent,
}


@router.get("/paginated")
def get_paginated_stocks(
    page: int = Query(1, ge=1),
    page_size: int = Query(5, ge=1, le=100),
    search: Optional[str] = Query(None, max_length=255),
    industry: Optional[str] = Query(None, max_length=255),
    movement: Literal["all", "gainers", "losers"] = "all",
    sort_by: Literal["symbol", "current_price", "change_percent"] = "symbol",
    order: Literal["asc", "desc"] = "asc",
    db: Session = Depends(get_db),
):
    query = db.query(Stock).filter(VALID_STOCK)

    if search and search.strip():
        keyword = f"%{search.strip()}%"
        query = query.filter(
            or_(Stock.symbol.ilike(keyword), Stock.company_name.ilike(keyword))
        )
    if industry:
        query = query.filter(Stock.industry == industry)
    if movement == "gainers":
        query = query.filter(Stock.change_percent > 0)
    elif movement == "losers":
        query = query.filter(Stock.change_percent < 0)

    total = query.count()
    total_pages = max(1, math.ceil(total / page_size))
    page = min(page, total_pages)

    column = SORT_COLUMNS[sort_by]
    column = column.desc() if order == "desc" else column.asc()

    rows = (
        query.order_by(column, Stock.symbol.asc())
        .offset((page - 1) * page_size)
        .limit(page_size)
        .all()
    )

    return {
        "items": [StockResponse.model_validate(r) for r in rows],
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
    }


@router.get("/overview")
def get_stock_overview(db: Session = Depends(get_db)):
    total = db.query(func.count(Stock.symbol)).filter(VALID_STOCK).scalar() or 0
    gainers = (
        db.query(func.count(Stock.symbol))
        .filter(VALID_STOCK, Stock.change_percent > 0)
        .scalar() or 0
    )
    losers = (
        db.query(func.count(Stock.symbol))
        .filter(VALID_STOCK, Stock.change_percent < 0)
        .scalar() or 0
    )

    top_gainer = (
        db.query(Stock).filter(VALID_STOCK)
        .order_by(Stock.change_percent.desc()).first()
    )
    top_loser = (
        db.query(Stock).filter(VALID_STOCK)
        .order_by(Stock.change_percent.asc()).first()
    )
    industries = [
        r[0]
        for r in db.query(Stock.industry)
        .filter(VALID_STOCK, Stock.industry.isnot(None))
        .distinct()
        .order_by(Stock.industry)
        .all()
    ]

    return {
        "total": total,
        "gainers": gainers,
        "losers": losers,
        "unchanged": total - gainers - losers,
        "top_gainer": StockResponse.model_validate(top_gainer) if top_gainer else None,
        "top_loser": StockResponse.model_validate(top_loser) if top_loser else None,
        "industries": industries,
    }