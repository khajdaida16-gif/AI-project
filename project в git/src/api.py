import logging
import os
import time
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .onnx_service import ONNXDiffusionService

LOGGER = logging.getLogger("ddpm_web")
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s %(message)s",
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ONNX = os.getenv("ONNX_MODEL_PATH", str(ROOT / "models" / "unet_exp3.onnx"))
DEFAULT_CONFIG = os.getenv("MODEL_CONFIG_PATH", str(ROOT / "configs" / "train_cifar10_exp3.yaml"))

app = FastAPI(title="DDPM CIFAR-10 ONNX Demo", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

service: ONNXDiffusionService | None = None
service_error: str | None = None


class GenerateRequest(BaseModel):
    sampler: Literal["ddim", "ddpm"] = "ddim"
    steps: int = Field(default=50, ge=1, le=1000)
    n_images: int = Field(default=8, ge=1, le=16)
    seed: int | None = Field(default=42, ge=0, le=2_147_483_647)
    class_label: str | int | None = Field(default="all")
    guidance: float = Field(default=3.0, ge=0.0, le=20.0)
    eta: float = Field(default=0.0, ge=0.0, le=1.0)


class CompareRequest(BaseModel):
    left_sampler: Literal["ddim", "ddpm"] = "ddim"
    left_steps: int = Field(default=50, ge=1, le=1000)
    right_sampler: Literal["ddim", "ddpm"] = "ddim"
    right_steps: int = Field(default=200, ge=1, le=1000)
    n_images: int = Field(default=8, ge=1, le=16)
    seed: int | None = Field(default=42, ge=0, le=2_147_483_647)
    class_label: str | int | None = Field(default="all")
    guidance: float = Field(default=3.0, ge=0.0, le=20.0)
    eta: float = Field(default=0.0, ge=0.0, le=1.0)


@app.on_event("startup")
def startup() -> None:
    global service, service_error
    try:
        service = ONNXDiffusionService(DEFAULT_ONNX, DEFAULT_CONFIG)
        service_error = None
        LOGGER.info("Model loaded: %s", DEFAULT_ONNX)
    except Exception as exc:  # pragma: no cover - startup diagnostic
        service = None
        service_error = str(exc)
        LOGGER.exception("Failed to load model: %s", exc)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    LOGGER.info("%s %s -> %s %.1fms", request.method, request.url.path, response.status_code, elapsed_ms)
    return response


@app.get("/health")
def health():
    return {
        "status": "ok" if service is not None else "degraded",
        "model_loaded": service is not None,
        "model_path": DEFAULT_ONNX,
        "config_path": DEFAULT_CONFIG,
        "error": service_error,
    }


@app.get("/model-info")
def model_info():
    if service is None:
        raise HTTPException(status_code=503, detail=f"Model is not loaded: {service_error}")
    return service.model_info()


@app.post("/generate")
@app.post("/predict")
def generate(req: GenerateRequest):
    if service is None:
        raise HTTPException(status_code=503, detail=f"Model is not loaded: {service_error}")
    try:
        result = service.generate(
            sampler=req.sampler,
            steps=req.steps,
            n_images=req.n_images,
            seed=req.seed,
            class_label=req.class_label,
            guidance=req.guidance,
            eta=req.eta,
        )
        # log only safe metadata
        LOGGER.info(
            "generate sampler=%s steps=%s eta=%s n=%s seed=%s class=%s guidance=%s time_ms=%.1f",
            result["sampler"],
            result["steps"],
            result["eta"],
            result["n_images"],
            result["seed"],
            req.class_label,
            result["guidance"],
            result["inference_time_ms"],
        )
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        LOGGER.exception("Generation failed")
        raise HTTPException(status_code=500, detail="Generation failed") from exc


@app.post("/compare")
def compare(req: CompareRequest):
    if service is None:
        raise HTTPException(status_code=503, detail=f"Model is not loaded: {service_error}")
    try:
        left = service.generate(
            sampler=req.left_sampler,
            steps=req.left_steps,
            n_images=req.n_images,
            seed=req.seed,
            class_label=req.class_label,
            guidance=req.guidance,
            eta=req.eta,
        )
        right = service.generate(
            sampler=req.right_sampler,
            steps=req.right_steps,
            n_images=req.n_images,
            seed=req.seed,
            class_label=req.class_label,
            guidance=req.guidance,
            eta=req.eta,
        )
        LOGGER.info(
            "compare left=%s/%s right=%s/%s eta=%s n=%s seed=%s class=%s",
            req.left_sampler, left["steps"], req.right_sampler, right["steps"], req.eta, req.n_images, req.seed, req.class_label,
        )
        return {"left": left, "right": right}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        LOGGER.exception("Comparison failed")
        raise HTTPException(status_code=500, detail="Comparison failed") from exc


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    return JSONResponse(status_code=exc.status_code, content={"error": exc.detail, "path": request.url.path})


web_dir = ROOT / "web"
if web_dir.exists():
    app.mount("/static", StaticFiles(directory=str(web_dir)), name="static")


@app.get("/", response_class=HTMLResponse)
def index():
    index_path = web_dir / "index.html"
    if not index_path.exists():
        return HTMLResponse("<h1>DDPM Web App</h1><p>web/index.html not found.</p>")
    return HTMLResponse(index_path.read_text(encoding="utf-8"))
