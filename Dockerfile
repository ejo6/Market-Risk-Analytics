# 1. The web page
FROM node:22-slim AS ui
WORKDIR /ui
COPY ui/package.json ui/package-lock.json ./
RUN npm ci
COPY ui/ ./
RUN npm run build

# 2. The Python package and its C++ extension, installed into a virtualenv
FROM python:3.12-slim AS build
RUN apt-get update && apt-get install -y --no-install-recommends g++ && rm -rf /var/lib/apt/lists/*
RUN python -m venv /opt/venv
WORKDIR /src
COPY pyproject.toml CMakeLists.txt ./
COPY cmake/ cmake/
COPY cpp/ cpp/
COPY bindings/ bindings/
COPY python/ python/
RUN /opt/venv/bin/pip install --no-cache-dir ".[ml,api]"

# 3. What ships: no compiler, no Node
FROM python:3.12-slim
RUN useradd --create-home mra && install -d -o mra -g mra /data
WORKDIR /app
COPY --from=build /opt/venv /opt/venv
COPY --from=ui /ui/dist ui/dist
COPY configs/ configs/
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    MRA_DATA_DIR=/data \
    MRA_ENV_FILE=/data/.env
USER mra
VOLUME /data
EXPOSE 8000
CMD ["mra-api", "--host", "0.0.0.0"]