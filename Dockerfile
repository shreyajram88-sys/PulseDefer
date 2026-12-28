# The live service only: no PyTorch, no recordings.
FROM python:3.13-slim
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
RUN pip install --no-cache-dir ".[serve]" && rm -rf /app/* && useradd --no-create-home pulse
USER pulse
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD ["python", "-c", "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=4)"]
CMD ["python", "-m", "pulsedefer.serving.api", "--host", "0.0.0.0"]
