"""Health endpoint — quick liveness + database reachability probe."""

from fastapi import APIRouter, HTTPException, Request

from api.schemas import HealthResponse


router = APIRouter(prefix="/api/v1", tags=["health"])


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    pool = request.app.state.pool
    try:
        async with pool.acquire() as conn:
            await conn.fetchval("SELECT 1")
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"[health] db unreachable: {exc}") from exc
    return HealthResponse(status="ok", db="ok")
