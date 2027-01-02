import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from backend.app.config import get_settings
from backend.app.refinement import (
    HoleRefiner,
    ModelUnavailableError,
    RefinementPairingError,
)
from backend.app.scenes import router as scenes_router
from backend.app.signaling import (
    OfferRequest,
    close_all_peer_connections,
    handle_offer,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    if settings.dit_checkpoint is not None:
        try:
            refiner = HoleRefiner(
                checkpoint_path=settings.dit_checkpoint,
                num_inference_steps=settings.num_inference_steps,
                history_noise_std=settings.history_noise_std,
                sampler=settings.refinement_sampler,
            )
            await asyncio.to_thread(refiner.preload)
        except ModelUnavailableError:
            # Keep the observed-scene fallback available when the model cannot load.
            pass
        except RefinementPairingError:
            # Mis-paired sampler/steps is a configuration error, not a fallback.
            raise
        except ValueError:
            pass
    yield
    await close_all_peer_connections()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title=settings.app_name, version=settings.version, lifespan=lifespan)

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

    @app.post("/offer")
    async def offer(request: OfferRequest, mode: str | None = None) -> dict[str, str]:
        try:
            return await handle_offer(request, mode=mode)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    app.include_router(scenes_router)

    return app


app = create_app()
