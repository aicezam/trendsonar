FROM public.ecr.aws/docker/library/python:3.11-slim-trixie

WORKDIR /app

ENV TZ=Asia/Shanghai \
    DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    # 关键：使用已经验证有对应浏览器版本的镜像
    PLAYWRIGHT_DOWNLOAD_HOST=https://npmmirror.com/mirrors/playwright

RUN ln -snf /usr/share/zoneinfo/$TZ /etc/localtime && echo $TZ > /etc/timezone

# 仅安装运行时必需工具、轻量中文字体与 Chromium Headless Shell 最小共享库（移除 build-essential / fonts-noto-cjk / xvfb 与多国冗余字体）
RUN sed -i 's/deb.debian.org/mirrors.aliyun.com/g' /etc/apt/sources.list.d/debian.sources \
    && apt-get update && apt-get install -y --no-install-recommends \
    curl \
    procps \
    tini \
    fonts-wqy-microhei \
    libasound2t64 \
    libatk-bridge2.0-0t64 \
    libatk1.0-0t64 \
    libatspi2.0-0t64 \
    libcairo2 \
    libcups2t64 \
    libdbus-1-3 \
    libdrm2 \
    libfontconfig1 \
    libfreetype6 \
    libgbm1 \
    libglib2.0-0t64 \
    libnspr4 \
    libnss3 \
    libpango-1.0-0 \
    libx11-6 \
    libxcb1 \
    libxcomposite1 \
    libxdamage1 \
    libxext6 \
    libxfixes3 \
    libxkbcommon0 \
    libxrandr2 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

# 一次安装 Python 依赖，并仅下载 Playwright 无头版 Chromium Headless Shell（省去 ~600MB 完整有头浏览器）
RUN python -m pip install --no-cache-dir --timeout 120 --retries 10 -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple \
    && python -c "import pydantic_ai, curl_cffi, trafilatura; print('deps OK')" \
    && python -m playwright install --only-shell chromium \
    && rm -rf /root/.cache/pip /tmp/*

COPY . .

EXPOSE 8193

ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["python", "main.py"]
