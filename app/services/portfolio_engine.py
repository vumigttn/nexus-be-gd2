import numpy as np
import pandas as pd
from typing import Dict, List, Any


class PortfolioEngineService:
    """Cluster 3: Scoring, Portfolio Allocation & Holdings Valuation Engine."""

    CAP_PER_STOCK = 0.35  # Giới hạn tối đa 35% / mã cổ phiếu

    # --- MODULE 3.1: STOCK SCORING ENGINE ---
    @classmethod
    def calculate_stock_scores(cls, analytics_data: Dict[str, Any]) -> Dict[str, float]:
        """
        Chuẩn hóa các chỉ số kỹ thuật/rủi ro từ Cluster 2 về thang điểm 0 - 100.
        """
        symbols = list(analytics_data.keys())
        if not symbols:
            return {}

        records = []
        for sym in symbols:
            item = analytics_data[sym]
            records.append({
                "symbol": sym,
                "return": item["performance"]["total_return_1y"],
                "sharpe": item["risk_metrics"]["sharpe_ratio"],
                "rsi": item["trend_indicators"]["rsi_14"],
                "is_macd_bullish": 1.0 if item["trend_indicators"]["macd"]["is_bullish"] else 0.0,
                "volatility": item["risk_metrics"]["annual_volatility"],
                "max_dd": abs(item["risk_metrics"]["max_drawdown"]),
            })

        df = pd.DataFrame(records).set_index("symbol")

        def min_max_scale(series: pd.Series, invert: bool = False) -> pd.Series:
            s_min, s_max = series.min(), series.max()
            if s_max == s_min:
                return pd.Series(50.0, index=series.index)
            scaled = (series - s_min) / (s_max - s_min) * 100.0
            return 100.0 - scaled if invert else scaled

        # 1. Return Score (35% Trọng số)
        return_score = min_max_scale(df["return"]) * 0.7 + min_max_scale(df["sharpe"]) * 0.3

        # 2. Trend Score (35% Trọng số)
        rsi_penalty = (df["rsi"] - 50.0).abs()
        rsi_score = min_max_scale(rsi_penalty, invert=True)
        trend_score = rsi_score * 0.6 + (df["is_macd_bullish"] * 100.0) * 0.4

        # 3. Risk Penalty (30% Trọng số)
        risk_score = min_max_scale(df["volatility"], invert=True) * 0.5 + min_max_scale(df["max_dd"], invert=True) * 0.5

        final_scores = (return_score * 0.35) + (trend_score * 0.35) + (risk_score * 0.30)
        return final_scores.round(2).to_dict()

    # --- MODULE 3.2: PORTFOLIO ALLOCATION ENGINE ---
    @classmethod
    def allocate_portfolio(
        cls,
        scores: Dict[str, float],
        total_investment: float = 10000.0,
        cap_percent: float = 35.0,
    ) -> Dict[str, Any]:
        """
        Phân bổ vốn dựa trên tỷ lệ Score và áp dụng ràng buộc Cap (mặc định 35%/mã).
        """
        if cap_percent <= 0 or cap_percent > 100:
            raise ValueError("cap_percent phải nằm trong khoảng (0, 100].")

        symbols = list(scores.keys())
        num_stocks = len(symbols)

        if num_stocks == 0:
            return {
                "total_investment": total_investment,
                "applied_cap_percent": round(cap_percent, 2),
                "weights_percent": {},
                "amount_allocated": {},
            }

        cap_ratio = cap_percent / 100.0
        effective_cap = cap_ratio
        if num_stocks * cap_ratio < 1.0:
            effective_cap = round(1.0 / num_stocks, 4)

        score_series = pd.Series(scores, dtype=float)
        total_score = score_series.sum()

        if total_score == 0:
            weights = pd.Series(1.0 / num_stocks, index=symbols)
        else:
            weights = score_series / total_score

        capped_weights = weights.copy()
        locked_symbols = set()

        while True:
            exceeded = capped_weights[capped_weights > effective_cap]
            new_exceeded = set(exceeded.index) - locked_symbols

            if not new_exceeded:
                break

            for sym in new_exceeded:
                capped_weights[sym] = effective_cap
                locked_symbols.add(sym)

            unlocked_symbols = list(set(symbols) - locked_symbols)
            if not unlocked_symbols:
                break

            remaining_weight = 1.0 - (len(locked_symbols) * effective_cap)
            unlocked_score_sum = score_series[unlocked_symbols].sum()

            if unlocked_score_sum > 0:
                for sym in unlocked_symbols:
                    capped_weights[sym] = (score_series[sym] / unlocked_score_sum) * remaining_weight
            else:
                for sym in unlocked_symbols:
                    capped_weights[sym] = remaining_weight / len(unlocked_symbols)

        allocations = (capped_weights * total_investment).round(2)

        return {
            "total_investment": total_investment,
            "applied_cap_percent": round(effective_cap * 100, 2),
            "weights_percent": (capped_weights * 100).round(2).to_dict(),
            "amount_allocated": allocations.to_dict(),
        }

    # --- MODULE 3.3: HOLDINGS VALUATION & WEIGHTS (Số lượng x Giá) ---
    @classmethod
    def evaluate_holdings(
        cls,
        holdings: List[Dict[str, Any]],
        cap_warning_percent: float = 35.0,
    ) -> Dict[str, Any]:
        """
        Tính định giá và tỷ trọng chuẩn cho danh mục nắm giữ:
            Giá trị mã i = Số lượng_i * Giá_i
            Tỷ trọng mã i (%) = (Giá trị mã i / Tổng giá trị danh mục) * 100
        Kiểm tra trùng mã, chuẩn hóa mã viết hoa và tính chỉ số tập trung HHI.
        """
        if not holdings:
            raise ValueError("Danh mục nắm giữ không được rỗng.")

        seen = set()
        normalized_items = []
        total_value = 0.0

        for item in holdings:
            raw_sym = item.get("symbol", "")
            symbol = raw_sym.strip().upper() if isinstance(raw_sym, str) else ""
            if not symbol:
                raise ValueError("Mã cổ phiếu không hợp lệ hoặc bị bỏ trống.")
            if symbol in seen:
                raise ValueError(f"Mã cổ phiếu bị trùng lặp trong danh mục: {symbol}")
            seen.add(symbol)

            quantity = float(item.get("quantity", 0))
            price = float(item.get("price", 0))
            if quantity <= 0:
                raise ValueError(f"Số lượng cổ phiếu của {symbol} phải lớn hơn 0.")
            if price <= 0:
                raise ValueError(f"Giá cổ phiếu của {symbol} phải lớn hơn 0.")

            market_value = quantity * price
            total_value += market_value
            normalized_items.append({
                "symbol": symbol,
                "quantity": quantity,
                "price": round(price, 2),
                "market_value": round(market_value, 2),
                "_raw_value": market_value,
            })

        weights_percent: Dict[str, float] = {}
        over_cap_symbols: List[str] = []
        hhi = 0.0

        evaluated_holdings = []
        for entry in normalized_items:
            ratio = entry["_raw_value"] / total_value
            weight_pct = round(ratio * 100.0, 2)
            weights_percent[entry["symbol"]] = weight_pct
            hhi += ratio ** 2
            if weight_pct > cap_warning_percent:
                over_cap_symbols.append(entry["symbol"])

            evaluated_holdings.append({
                "symbol": entry["symbol"],
                "quantity": entry["quantity"],
                "price": entry["price"],
                "market_value": entry["market_value"],
                "weight_percent": weight_pct,
            })

        return {
            "total_value": round(total_value, 2),
            "holdings_count": len(evaluated_holdings),
            "holdings": evaluated_holdings,
            "weights_percent": weights_percent,
            "hhi_index": round(hhi, 4),
            "concentration_warnings": over_cap_symbols,
        }
