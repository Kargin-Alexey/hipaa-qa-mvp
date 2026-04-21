FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

COPY requirements-ui.txt .
RUN pip install -r requirements-ui.txt

COPY ui ./ui

EXPOSE 7860

CMD ["python", "ui/gradio_app.py"]
