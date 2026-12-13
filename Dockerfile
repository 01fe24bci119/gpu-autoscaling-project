FROM pytorch/pytorch:2.11.0-cuda12.8-cudnn9-runtime

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    TORCH_HOME=/app/.torch-cache

COPY requirements.txt .
RUN pip install --no-cache-dir --break-system-packages -r requirements.txt

RUN python -c "from torchvision.models import resnet50, ResNet50_Weights; resnet50(weights=ResNet50_Weights.DEFAULT)"

COPY inference/ inference/
COPY monitoring/ monitoring/
COPY prediction/ prediction/
COPY autoscaling/ autoscaling/
COPY workload/ workload/
COPY kubernetes/ kubernetes/
COPY data/workloads/ data/workloads/

EXPOSE 8003 8004

CMD ["uvicorn", "inference.gpu_server_api:app", "--host", "0.0.0.0", "--port", "8004"]
