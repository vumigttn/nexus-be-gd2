# Bộ test tự động (Auto Check) – Nexus Backend

Không cần PostgreSQL, test dùng SQLite in-memory và giả lập phản hồi AI.

## Chạy trên máy

```bash
pip install -r requirements-dev.txt
pytest                      # chạy toàn bộ
pytest --cov=app            # kèm độ phủ code
pytest tests/test_api.py    # chạy 1 file
```

## Chạy tự động trên GitHub

File `.github/workflows/ci.yml` tự chạy `pytest` mỗi lần push hoặc mở Pull Request.
Kết quả xem ở tab **Actions** của repo (✅ / ❌). Báo cáo `test-results.xml` và `coverage.xml` được đính kèm ở mỗi lần chạy.

## Các file test

| File | Kiểm tra |
|---|---|
| `test_analysis.py` | Làm sạch dữ liệu giá, Return/RSI/MACD/Volatility/Drawdown/Sharpe/Beta; dữ liệu thiếu nặng, giá ≤ 0, thị trường sập, giá đi ngang |
| `test_portfolio.py` | Chấm điểm 0–100, phân bổ vốn: tổng 100%, tổng tiền khớp vốn, trần 35%/mã |
| `test_ai_explanation.py` | Guardrails chống bịa mã / sai số tiền, fallback khi AI lỗi, prompt chỉ chứa dữ liệu thật, dữ liệu cực đoan |
| `test_api.py` | Các endpoint: status code, cấu trúc JSON, input lỗi (vốn ≤ 0, mã không tồn tại, mã trùng) |

## Test `xfail` = lỗi đã biết

Các test đánh dấu `xfail` mô tả lỗi có thật trong code hiện tại. Chúng không làm CI đỏ, nhưng hiện trong báo cáo (`XFAIL ... - BUG: ...`).
Khi nhóm Backend sửa xong, test sẽ chuyển sang `XPASS`: lúc đó chỉ cần xóa dòng `@pytest.mark.xfail`.
