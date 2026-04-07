# 多模态大语言模型训练 API 服务
# 支持 ARM64 (Apple Silicon, AWS Graviton) 和 AMD64 (x86_64)

FROM --platform=$TARGETPLATFORM python:3.11-slim

ARG TARGETPLATFORM
ARG BUILDPLATFORM

LABEL maintainer="MLLM Training API"
LABEL description="Multi-modal Large Language Model Training REST API Service"

# 设置环境变量
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PIP_NO_CACHE_DIR=1
ENV PIP_DISABLE_PIP_VERSION_CHECK=1
ENV HF_HOME=/root/.cache/huggingface
ENV TRANSFORMERS_CACHE=/root/.cache/huggingface/transformers
ENV HF_ENDPOINT=https://hf-mirror.com

# 配置 apt 镜像源（使用阿里云镜像加速）
RUN sed -i 's/deb.debian.org/mirrors.aliyun.com/g' /etc/apt/sources.list.d/debian.sources 2>/dev/null || \
    sed -i 's/deb.debian.org/mirrors.aliyun.com/g' /etc/apt/sources.list 2>/dev/null || true

# 安装系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    wget \
    curl \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && apt-get clean

# 创建工作目录
WORKDIR /app

# 复制依赖文件
COPY requirements.txt /app/requirements.txt

# 配置 pip 国内镜像源（阿里云）
RUN pip config set global.index-url https://mirrors.aliyun.com/pypi/simple/ && \
    pip config set global.trusted-host mirrors.aliyun.com

# 安装 Python 依赖
# 注意: 对于 GPU 支持，需要在运行时挂载 NVIDIA 驱动
RUN pip install --upgrade pip && \
    pip install -r requirements.txt

# 复制应用代码
COPY . /app

# 创建必要的目录
RUN mkdir -p /app/data/raw \
    /app/data/processed \
    /app/data/uploads \
    /app/outputs \
    /app/logs \
    /app/checkpoints

# 暴露端口
EXPOSE 8000

# 健康检查
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# 启动命令
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
