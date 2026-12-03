# syntax=docker/dockerfile:1
FROM python:3.11-slim-bookworm AS mediapipe
WORKDIR /assets
ADD --checksum=sha256:5134a3aad27a58b93da0088d431f366da362b44e3ccfbe3462b3827a839011b1 https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/1/pose_landmarker_full.task pose_landmarker_full.task
ADD --checksum=sha256:343736570f433c0100ffc360dbe70f09cc502a5fc573f5cd95954692edc9cfde https://registry.npmjs.org/@mediapipe/tasks-vision/-/tasks-vision-0.10.21.tgz /tmp/vision.tgz
RUN mkdir -p web/0.10.21 \
    && tar -xzf /tmp/vision.tgz -C web/0.10.21 --strip-components=1 package/vision_bundle.mjs package/wasm \
    && chmod -R a+rX /assets

FROM python:3.11-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1

WORKDIR /app
COPY deploy/dokploy/requirements.txt ./
RUN python -m pip install --no-cache-dir --only-binary=:all: -r requirements.txt

COPY scripts/serve_rehab26_live.py scripts/rehab26_live.py scripts/rehab26_repetition_detector.py scripts/rehab26_features.py scripts/predict_rehab26.py scripts/
COPY web/live/index.html web/live/app.js web/live/styles.css web/live/
COPY models/rehab26_baseline/squat_geometry.joblib models/rehab26_baseline/
COPY --from=mediapipe /assets/ data/raw/mediapipe/

USER 65532:65532
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
    CMD ["python", "-c", "from urllib.request import urlopen; urlopen('http://127.0.0.1:8000/', timeout=2).close()"]
CMD ["python", "scripts/serve_rehab26_live.py", "--host", "0.0.0.0", "--port", "8000"]
