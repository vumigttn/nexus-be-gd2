from typing import Optional
from fastapi import APIRouter, Query

from app.services.cache_service import api_cache

router = APIRouter(prefix="/cache", tags=["Cache & Performance"])


@router.get("/stats", summary="Xem thống kê hiệu năng Caching (hits, misses, hit_rate)")
def get_cache_stats():
    return {"status": "success", "cache": api_cache.get_stats()}


@router.post("/clear", summary="Xóa bộ nhớ đệm (toàn bộ hoặc theo prefix)")
def clear_cache(prefix: Optional[str] = Query(default=None, description="Prefix namespace cần xóa, ví dụ 'stocks:'")):
    removed = api_cache.invalidate(prefix=prefix)
    return {
        "status": "success",
        "removed_entries": removed,
        "prefix": prefix,
    }
