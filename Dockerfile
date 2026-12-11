FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    MPLBACKEND=Agg MPLCONFIGDIR=/tmp/idz10-mpl \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    IDZ_DB=/app/data/experiments.sqlite3
WORKDIR /app
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt && mkdir data
COPY app.py engine.py storage.py ./ 
COPY templates/ templates/
COPY static/ static/
EXPOSE 8501
CMD ["waitress-serve", "--listen=0.0.0.0:8501", "--call", "app:create_app"]
