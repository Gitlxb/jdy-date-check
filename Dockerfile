# 应用镜像：基于已构建的镜像
FROM img-date-check-base:latest

WORKDIR /app

COPY --chown=appuser:appuser app ./app
COPY --chown=appuser:appuser scripts ./scripts
COPY --chown=appuser:appuser event_calendar.json .

USER appuser

EXPOSE 8090

HEALTHCHECK --interval=30s --timeout=5s --start-period=45s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8090/healthz || exit 1

# workers 默认 2：每 worker 1 个 OCR 引擎（约 200MB），可同时处理 2 个请求
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port 8090 --workers ${UVICORN_WORKERS:-1}"]
