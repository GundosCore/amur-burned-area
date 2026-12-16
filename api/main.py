"""Локальный сервер, без базы пользовательских загрузок."""
from threading import Lock

from fastapi import FastAPI, UploadFile, Form, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from api.analysis import analyze, CATBOOST, FOREST, MAX_SIZE
from api.demo import DEMO
from api.reference import evidence, MODEL, RUNS, REVIEW, CHECKS, BOOST

app = FastAPI(title="Архара • анализ гарей", version="1.0")
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "testserver"])
lock = Lock()

FILES = {
    "comparison.json": MODEL / "comparison.json",
    "comparison-all.json": BOOST / "comparison.json",
    "validation.png": MODEL / "validation-preview.png",
    "dates.csv": REVIEW / "check_dates.csv",
    **{p.name: p for p in RUNS.values()},
    **{p.name: p for p in CHECKS.values()},
    **{f"{key}.png": REVIEW / f"example_{key}.png" for key in ("A", "B")},
}


@app.get("/api/experiments")
def experiments():
    return evidence()


@app.get("/api/evidence/{name}")
def evidence_file(name: str):
    if name not in FILES:
        raise HTTPException(404, "Материал не найден.")
    return FileResponse(FILES[name], filename=None if name.endswith(".png") else name)


@app.middleware("http")
async def check_size(request: Request, call_next):
    from fastapi.responses import JSONResponse
    if request.method == "POST":
        length = request.headers.get("content-length", "")
        if not length.isdecimal() or int(length) > 2 * MAX_SIZE + 65536:
            return JSONResponse({"detail": "Допускается до 30 МБ на снимок."}, status_code=413)
        if request.headers.get("sec-fetch-site") == "cross-site":
            return JSONResponse({"detail": "Откройте приложение локально."}, status_code=403)
    return await call_next(request)


@app.get("/api/status")
def status():
    return {"demo": all((DEMO / f"{side}.tif").is_file() for side in ("before", "after")),
            "forest": FOREST.is_file(), "catboost": CATBOOST.is_file()}


@app.get("/api/demo/{side}")
def demo_file(side: str):
    if side not in ("before", "after") or not (DEMO / f"{side}.tif").is_file():
        raise HTTPException(404, "Снимок отсутствует.")
    return FileResponse(DEMO / f"{side}.tif", filename=f"{side}.tif")


@app.post("/api/analyze")
def analysis(method: str = Form("all"), source: str = Form("demo"),
             before: UploadFile | None = None, after: UploadFile | None = None):
    if not lock.acquire(blocking=False):
        raise HTTPException(409, "Уже выполняется расчёт. Повторите через несколько секунд.")
    try:
        if source == "demo" and before is None and after is None:
            pair = [(DEMO / f"{side}.tif").read_bytes() for side in ("before", "after")]
        elif source == "upload" and before and after:
            pair = [f.file.read(MAX_SIZE + 1) for f in (before, after)]
        else:
            raise HTTPException(422, "Выберите два снимка или переключитесь на пример.")
        return analyze(*pair, method, demo=source == "demo")
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(503, "Данные или модель отсутствуют. Проверьте комплект DVC.") from exc
    except RuntimeError as exc:
        raise HTTPException(503, "Ошибка расчёта. Проверьте версию модели и данные DVC.") from exc
    finally:
        lock.release()


app.mount("/", StaticFiles(directory="viewer/dist", html=True), name="viewer")
