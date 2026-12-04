FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
# The default PyPI torch wheel for Linux x86_64 ships with CUDA support.
RUN pip install --no-cache-dir -r requirements.txt

# TensorRT for `tracker engines` (about +2.5 GB). The package must match torch's CUDA major
# version, so read it from torch. TensorRT 11 builds FP16 engines through NVIDIA ModelOpt;
# Ultralytics would install it at export time, but pins torch by its local build name
# (e.g. 2.15.0+cu132), which isn't on PyPI - so install it here, holding torch where it is.
# Build with --build-arg TENSORRT=false to leave all this out.
ARG TENSORRT=true
RUN if [ "$TENSORRT" = "true" ]; then \
      CU=$(python -c "import torch; print((torch.version.cuda or '12').split('.')[0])") \
      && python -c "import torch; print('torch==' + torch.__version__.split('+')[0])" > /tmp/keep-torch.txt \
      && pip install --no-cache-dir -c /tmp/keep-torch.txt \
           "tensorrt-cu${CU}" onnx onnxslim "nvidia-modelopt[onnx]>=0.44"; \
    fi

COPY tracker ./tracker

# Pose weights are downloaded on first run; keep them in the mounted /models
ENV YOLO_CONFIG_DIR=/models/.ultralytics
WORKDIR /models
ENV PYTHONPATH=/app

ENTRYPOINT ["python", "-m", "tracker.main"]
CMD ["watch"]
