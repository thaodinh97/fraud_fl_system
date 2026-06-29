# Sử dụng Python gọn nhẹ
FROM python:3.10-slim

WORKDIR /app

# Copy file requirements và cài đặt
COPY requirements.txt .
RUN pip install --no-cache-dir fastapi uvicorn boto3 pydantic

# Copy mã nguồn
COPY orchestrator.py .

# Mở cổng 8000 cho FastAPI
EXPOSE 8000

# Lệnh khởi động
CMD ["uvicorn", "orchestrator:app", "--host", "0.0.0.0", "--port", "8000"]