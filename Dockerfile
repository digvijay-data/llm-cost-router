FROM python:3.13-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY costrouter costrouter
COPY config config
COPY dashboard dashboard
COPY docs/benchmark.json docs/benchmark.json
COPY data/demo_requests.csv.gz data/demo_requests.csv.gz
ENV COSTROUTER_MODEL_DIR=/app/models HOST=0.0.0.0 PORT=8000
RUN python -c "from costrouter.embed import download; download()"
RUN useradd --create-home app && mkdir /state && chown app /state
USER app
VOLUME /state
ENV COSTROUTER_DB=/state/costrouter.db
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')"
CMD ["python", "-m", "costrouter", "serve"]
