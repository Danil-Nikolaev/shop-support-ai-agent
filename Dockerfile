FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SHOP_DB_PATH=/data/shop.db \
    TRACES_DIR=/data/traces

WORKDIR /app

COPY pyproject.toml ./
COPY shop_agent ./shop_agent
COPY eval ./eval
COPY shop ./shop

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir . && \
    addgroup --system --gid 10001 agent && \
    adduser --system --uid 10001 --ingroup agent --no-create-home agent && \
    mkdir -p /data/traces && \
    chown -R agent:agent /data && \
    chmod -R a+rX,a-w /app

USER 10001:10001

EXPOSE 8000

CMD ["uvicorn", "shop_agent.web:app", "--host", "0.0.0.0", "--port", "8000"]
