# Equation2Image backend: FastAPI + NumPy/SciPy (deployed on Render via ../render.yaml)
# (also runs anywhere: docker build -t e2i backend && docker run -p 7860:7860 e2i)
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# run as an unprivileged user
RUN useradd --create-home --uid 1000 user
WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY --chown=user . .
USER user

# runtime data is ephemeral (lost on restart); the public instance scopes lists to each browser
ENV E2I_DATA_DIR=/tmp/e2i-data \
    E2I_SCOPE_BY_CLIENT=1 \
    E2I_WORKERS=2 \
    PORT=7860

EXPOSE 7860
CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT}"]
