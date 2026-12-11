from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.config import get_settings


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title=settings.app_name, version=settings.version)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health() -> dict[str, str]:
        return {
            "status": "ok",
            "service": settings.app_name,
            "version": settings.version,
        }

    @app.get("/api/config")
    def api_config() -> dict[str, object]:
        return {
            "signaling_url": f"http://{settings.host}:{settings.port}",
            "video_fps": 10,
            "frame_size": [640, 480],
        }

    return app


app = create_app()
