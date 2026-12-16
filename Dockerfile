FROM node:24-alpine AS web
WORKDIR /web
COPY viewer/package*.json ./
RUN npm ci --no-audit --no-fund
COPY viewer/index.html viewer/tsconfig.json ./
COPY viewer/src/ src/
RUN npm run build

FROM python:3.12-slim
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
COPY api/requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
RUN apt-get update && apt-get install -y --no-install-recommends libexpat1 libgomp1 && rm -rf /var/lib/apt/lists/*
COPY model/requirements-boost.txt model/
RUN pip install --no-cache-dir --retries 6 --timeout 120 -r model/requirements-boost.txt
COPY api/*.py api/
COPY model/*.py model/
COPY burn_mask.py rf_experiment.py validate_inputs.py ./
COPY test/runs/*.json test/runs/
COPY test/runs/boosting/*.json test/runs/boosting/
COPY docs/ docs/
COPY task3/review/ task3/review/
COPY --from=web /web/dist/ viewer/dist/
USER 10001
CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
