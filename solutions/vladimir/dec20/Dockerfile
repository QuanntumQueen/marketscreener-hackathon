FROM python:3.11-slim-bookworm AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements-cpu.txt .
RUN sed '/^torch==/d' requirements-cpu.txt > /tmp/base.txt && pip install --no-cache-dir -r /tmp/base.txt
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.14.0 && pip check
RUN mkdir /state && chown 10001:10001 /state
COPY ms_*.py test_*.py examples.json Decision.html Stack.html ./
USER 10001:10001
ENV MS_BIND=0.0.0.0 MS_PORT=8080 MS_STATE=/state MS_MODELS=/models
EXPOSE 8080
HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=3 CMD python -c "import urllib.request,os; urllib.request.urlopen('http://127.0.0.1:'+os.getenv('MS_PORT','8080')+'/ready', timeout=3)"
CMD ["python","ms_service.py"]
