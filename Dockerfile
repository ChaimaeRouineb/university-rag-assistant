# Lite image by default. Full mode: docker build --build-arg REQUIREMENTS=requirements-full.txt --build-arg MODE=full .
FROM python:3.12-slim

ARG REQUIREMENTS=requirements-lite.txt
ARG MODE=lite
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 UNIASSIST_MODE=${MODE} \
    UNIASSIST_INDEX_DIR=/app/artifacts/index PYTHONPATH=/app/src

WORKDIR /app
COPY requirements-lite.txt requirements-full.txt ./
RUN pip install --no-cache-dir -r ${REQUIREMENTS}

COPY src ./src
COPY app ./app
COPY data ./data

# Build the index at image build time in lite mode; in full mode it is built on first start.
RUN if [ "$MODE" = "lite" ]; then python -m uniassist build-index; fi

RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "uniassist.api:app", "--host", "0.0.0.0", "--port", "8000"]
