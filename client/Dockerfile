FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY ../requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY client/client.py .
COPY client/data_loader.py .
COPY client/sisa_exact.py .

RUN mkdir -p /app/data

ENTRYPOINT ["python", "client.py"]

CMD ["--cid", "0", "--server-address", "server:8080", "--data-dir", "./data"]