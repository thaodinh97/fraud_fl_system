
FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY ../requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY server/server.py .

EXPOSE 8080

# Chạy Server ở chế độ gRPC
ENTRYPOINT ["python", "server.py", "--mode", "grpc"]
CMD ["--address", "0.0.0.0:8080"]