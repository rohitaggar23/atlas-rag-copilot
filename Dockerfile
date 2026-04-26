FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml README.md /app/
COPY src /app/src
COPY configs /app/configs
COPY data /app/data

RUN pip install --no-cache-dir -e .

ENV ATLAS_RAG_CONFIG=configs/dev.yaml
EXPOSE 8000

CMD ["atlas-rag", "serve", "--host", "0.0.0.0", "--port", "8000", "--config", "configs/dev.yaml"]
