import os
from contextlib import asynccontextmanager

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from app.clients.redis_client import close_redis, init_redis
from app.db.database import close_db, init_db

# Load env vars FIRST — before any module that reads os.getenv() at import time
load_dotenv()


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        await init_db()
        app.state.db_ready = True
        print("PostgreSQL database initialized")
    except Exception as e:
        app.state.db_ready = False
        print(f"Warning: PostgreSQL unavailable, running without DB logging: {e}")

    try:
        app.state.redis = await init_redis()
        print("Redis client initialized")
    except Exception as e:
        app.state.redis = None
        print(f"Warning: Redis unavailable, running without cache/rate-limit: {e}")

    # One shared LLMService instance; same object imported by both endpoint
    # modules. Attached to app.state so request handlers / future DI paths
    # can resolve it without a second instantiation.
    app.state.llm_service = get_llm_service()

    yield

    await app.state.llm_service.aclose()

    if app.state.redis is not None:
        await close_redis()
        print("Redis client closed")

    if app.state.db_ready:
        await close_db()
        print("PostgreSQL pool closed")

# Routers are imported HERE — after app object exists — so asyncio.Semaphore
# objects inside LLMService are created inside an active event loop context.
from app.api.endpoints import router as chat
from app.api.monitoring import router as monitoring
from app.api.openai_endpoints import router as openai_compatible
from app.middleware.monitoring import MonitoringMiddleware
from app.services.llm_services import get_llm_service

app = FastAPI(lifespan=lifespan)


@app.get("/debug")
async def debug():
    return {
        "app_running": True,
        "db_ready": getattr(app.state, "db_ready", False),
        "redis_ready": getattr(app.state, "redis", None) is not None,
        "routes": [
            {
                "path": getattr(route, "path", None) or getattr(route, "name", str(route)),
                "methods": sorted(list(route.methods)) if hasattr(route, "methods") and route.methods else [],
            }
            for route in app.routes
        ],
    }


app.add_middleware(MonitoringMiddleware)


@app.middleware("http")
async def ensure_json_utf8_charset(request: Request, call_next):
    response = await call_next(request)
    content_type = response.headers.get("content-type", "")
    if content_type.startswith("application/json") and "charset=" not in content_type.lower():
        response.headers["content-type"] = "application/json; charset=utf-8"
    return response


app.include_router(chat)
app.include_router(openai_compatible)
app.include_router(monitoring)

try:
    app.mount("/static", StaticFiles(directory="app/static"), name="static")
except RuntimeError as e:
    print(f"Warning: Could not mount static files: {e}")


@app.get("/")
async def root():
    return {"status": "LLMHub running", "version": "0.1.2"}

@app.get("/hi")
async def great():
    return {"message": "Welcome!"}

if __name__ == "__main__":
    uvicorn.run("app.main:app", host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
