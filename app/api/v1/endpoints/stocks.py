from typing import List, Literal, Optional
import math

from fastapi import APIRouter, Depends, Query
from sqlalchemy import and_, case, func, or_
from sqlalchemy.orm import Session

from app.database import get_db
from app.models.stock import Stock
from app.schemas.stock import StockResponse
from app.services.cache_service import api_cache, make_cache_key

router = APIRouter(
    prefix="/stocks",
    tags=["Stocks"]
)

STOCKS_CACHE_TTL = 30.0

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


@router.get("", response_model=List[StockResponse])
def get_all_stocks(db: Session = Depends(get_db)):
    """
    Lấy danh sách cổ phiếu hợp lệ (Đã có đủ current_price, change_amount, change_percent
    và giá trị phải khác 0 / khác None).
    """
    return db.query(Stock).filter(VALID_STOCK).order_by(Stock.symbol.asc()).all()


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
    clean_search = search.strip() if search else ""
    clean_industry = industry.strip() if industry else ""
    cache_key = make_cache_key(
        "stocks:paginated",
        page=page,
        page_size=page_size,
        search=clean_search.lower(),
        industry=clean_industry,
        movement=movement,
        sort_by=sort_by,
        order=order,
    )

    def _load():
        query = db.query(Stock).filter(VALID_STOCK)

        if clean_search:
            keyword = f"%{clean_search}%"
            query = query.filter(
                or_(Stock.symbol.ilike(keyword), Stock.company_name.ilike(keyword))
            )
        if clean_industry:
            query = query.filter(Stock.industry == clean_industry)
        if movement == "gainers":
            query = query.filter(Stock.change_percent > 0)
        elif movement == "losers":
            query = query.filter(Stock.change_percent < 0)

        total = query.count()
        total_pages = max(1, math.ceil(total / page_size))
        safe_page = min(page, total_pages)

        column = SORT_COLUMNS[sort_by]
        column = column.desc() if order == "desc" else column.asc()

        rows = (
            query.order_by(column, Stock.symbol.asc())
            .offset((safe_page - 1) * page_size)
            .limit(page_size)
            .all()
        )

        return {
            "items": [StockResponse.model_validate(r).model_dump() for r in rows],
            "total": total,
            "page": safe_page,
            "page_size": page_size,
            "total_pages": total_pages,
        }

    return api_cache.get_or_set(cache_key, _load, ttl=STOCKS_CACHE_TTL)


@router.get("/overview")
def get_stock_overview(db: Session = Depends(get_db)):
    cache_key = make_cache_key("stocks:overview")

    def _load():
        # Gộp 3 truy vấn COUNT riêng lẻ thành 1 câu SQL tổng hợp có điều kiện
        agg = (
            db.query(
                func.count(Stock.id).label("total"),
                func.coalesce(
                    func.sum(case((Stock.change_percent > 0, 1), else_=0)), 0
                ).label("gainers"),
                func.coalesce(
                    func.sum(case((Stock.change_percent < 0, 1), else_=0)), 0
                ).label("losers"),
            )
            .filter(VALID_STOCK)
            .one()
        )

        total = int(agg.total or 0)
        gainers = int(agg.gainers or 0)
        losers = int(agg.losers or 0)

        top_gainer = (
            db.query(Stock)
            .filter(VALID_STOCK)
            .order_by(Stock.change_percent.desc(), Stock.symbol.asc())
            .first()
        )
        top_loser = (
            db.query(Stock)
            .filter(VALID_STOCK)
            .order_by(Stock.change_percent.asc(), Stock.symbol.asc())
            .first()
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
            "top_gainer": StockResponse.model_validate(top_gainer).model_dump() if top_gainer else None,
            "top_loser": StockResponse.model_validate(top_loser).model_dump() if top_loser else None,
            "industries": industries,
        }

    return api_cache.get_or_set(cache_key, _load, ttl=STOCKS_CACHE_TTL)
