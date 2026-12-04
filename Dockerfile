# The web page (web/) for a host such as Render or Google Cloud Run; TigerGraph runs in TigerGraph Cloud.
# Set GEMINI_API_KEY, TG_HOST and TG_SECRET on the host. No key is part of the image.
FROM node:20-slim AS page
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/index.html web/vite.config.js ./
COPY web/src src
RUN npm run build

FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 TIKTOKEN_CACHE_DIR=/opt/models FASTEMBED_CACHE_PATH=/opt/models WEB_PUBLIC=1
COPY requirements.lock ./
RUN pip install --no-cache-dir -r requirements.lock
COPY agentic agentic
# The settings the submitted answers were made with; the host's variables come first.
COPY .env.example .env
RUN python -c "from agentic.ingest.vectors import embed_query; embed_query('ready')"
ENV HF_HUB_OFFLINE=1
COPY submission submission
COPY web/server.py web/server.py
COPY web/questions.json web/questions.json
COPY --from=page /web/dist web/dist
CMD ["python", "web/server.py"]
