# syntax=docker/dockerfile:1.6
FROM python:3.11-slim AS base

# Avoid Python writing .pyc files and ensure stdout/stderr are unbuffered.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple \
    PIP_TRUSTED_HOST=pypi.tuna.tsinghua.edu.cn \
    PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/cpu

WORKDIR /app

# Switch Debian sources to a faster mirror and install system dependencies.
RUN set -eux; \
    if [ -f /etc/apt/sources.list ]; then \
        sed -i 's|http://deb.debian.org/debian|https://mirrors.tuna.tsinghua.edu.cn/debian|g' /etc/apt/sources.list; \
        sed -i 's|http://security.debian.org/debian-security|https://mirrors.tuna.tsinghua.edu.cn/debian-security|g' /etc/apt/sources.list; \
    fi; \
    if [ -f /etc/apt/sources.list.d/debian.sources ]; then \
        sed -i 's|http://deb.debian.org/debian|https://mirrors.tuna.tsinghua.edu.cn/debian|g' /etc/apt/sources.list.d/debian.sources; \
        sed -i 's|http://security.debian.org/debian-security|https://mirrors.tuna.tsinghua.edu.cn/debian-security|g' /etc/apt/sources.list.d/debian.sources; \
    fi; \
    apt-get update; \
    # 【修改点1】添加 git，否则 pip install git+... 会失败
    apt-get install --no-install-recommends -y libgl1 libgomp1 libglib2.0-0 git; \
    rm -rf /var/lib/apt/lists/*

# Install Python dependencies first to leverage build caching.
COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip pip install --default-timeout=600 -r requirements.txt

# Copy application source.
COPY app ./app
# 【修改点2】删除了 COPY pni ./pni，因为 pni 文件夹已经被移入 app/services/pni 了
COPY models.yaml .
COPY model_store ./model_store
COPY model_configs ./model_configs

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]