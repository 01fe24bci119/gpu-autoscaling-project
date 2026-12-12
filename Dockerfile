FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TORCH_HOME=/app/.torch-cache

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY inference/ inference/
COPY monitoring/ monitoring/
COPY prediction/ prediction/
COPY autoscaling/ autoscaling/
COPY workload/ workload/
COPY kubernetes/ kubernetes/

EXPOSE 8003 8004

CMD ["uvicorn", "inference.gpu_server_api:app", "--host", "0.0.0.0", "--port", "8004"]
