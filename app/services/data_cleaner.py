import logging
from typing import List
import pandas as pd
import numpy as np
from sqlalchemy.orm import Session
from app.models.stock import Stock, StockPriceHistory

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def normalize_symbols(symbols: List[str]) -> List[str]:
    """Chuẩn hóa danh sách mã cổ phiếu: bỏ khoảng trắng, viết hoa, loại trùng giữ thứ tự."""
    seen = set()
    normalized: List[str] = []
    for raw in symbols or []:
        if not isinstance(raw, str):
            continue
        sym = raw.strip().upper()
        if sym and sym not in seen:
            seen.add(sym)
            normalized.append(sym)
    return normalized


class DataCleanerService:
    """Module 1.2: Lấy dữ liệu từ DB (tối ưu JOIN + giới hạn cửa sổ ngày), làm sạch NaN/giá lỗi và tạo Price Matrix."""

    @staticmethod
    def get_cleaned_price_matrix(db: Session, symbols: List[str], limit_days: int = 252) -> pd.DataFrame:
        """
        Lấy giá đóng cửa của danh sách mã cổ phiếu từ DB và tạo Cleaned Price Matrix.

        :param db: Session SQLAlchemy
        :param symbols: Danh sách mã (ví dụ: ["AAPL", "MSFT", "NVDA"])
        :param limit_days: Số ngày giao dịch gần nhất (mặc định 252 ngày ~ 1 năm)
        :return: DataFrame với Index = Ngày (Date), Columns = Các Ticker
        """
        clean_symbols = normalize_symbols(symbols)
        if not clean_symbols:
            return pd.DataFrame()

        logger.info(f"🧹 [Module 1.2] Bắt đầu truy xuất và làm sạch dữ liệu cho: {clean_symbols}")

        # 1. Tìm ngày mốc (cutoff) để đẩy điều kiện giới hạn limit_days xuống SQL,
        # tránh kéo toàn bộ lịch sử nhiều năm vào bộ nhớ Python.
        cutoff_date = None
        if limit_days and limit_days > 0:
            cutoff_row = (
                db.query(StockPriceHistory.date)
                .join(Stock, Stock.id == StockPriceHistory.stock_id)
                .filter(Stock.symbol.in_(clean_symbols))
                .distinct()
                .order_by(StockPriceHistory.date.desc())
                .offset(limit_days - 1)
                .limit(1)
                .first()
            )
            if cutoff_row is not None:
                cutoff_date = cutoff_row[0]

        # 2. Một câu SQL JOIN duy nhất lấy (symbol, date, close_price) thay vì 2 query riêng
        query = (
            db.query(
                Stock.symbol,
                StockPriceHistory.date,
                StockPriceHistory.close_price,
            )
            .join(Stock, Stock.id == StockPriceHistory.stock_id)
            .filter(Stock.symbol.in_(clean_symbols))
        )
        if cutoff_date is not None:
            query = query.filter(StockPriceHistory.date >= cutoff_date)

        raw_records = query.order_by(StockPriceHistory.date.asc()).all()
        if not raw_records:
            logger.warning("⚠️ Không có dữ liệu lịch sử giá trong DB.")
            return pd.DataFrame()

        # 3. Chuyển đổi thành Pandas DataFrame
        df_raw = pd.DataFrame(raw_records, columns=["symbol", "date", "close_price"])
        df_raw["close_price"] = pd.to_numeric(df_raw["close_price"], errors="coerce")

        # 4. Pivot Table để tạo Matrix: Rows = Date, Columns = Symbol
        price_matrix = df_raw.pivot(index="date", columns="symbol", values="close_price")
        price_matrix = price_matrix.sort_index()

        if limit_days and len(price_matrix) > limit_days:
            price_matrix = price_matrix.tail(limit_days)

        # --- QUY TRÌNH LÀM SẠCH (DATA CLEANING) ---
        # A. Kiểm tra và xử lý giá <= 0
        price_matrix[price_matrix <= 0] = np.nan

        # B. Xử lý các ngày thiếu dữ liệu do lệch lịch nghỉ lễ
        price_matrix = price_matrix.ffill().bfill()

        # C. Xóa các cột vẫn toàn NaN nếu có
        price_matrix = price_matrix.dropna(axis=1, how="all")

        logger.info(f"✅ [Module 1.2] Hoàn tất Matrix! Kích thước: {price_matrix.shape} (Dòng: Ngày, Cột: Mã)")
        return price_matrix
