FROM public.ecr.aws/docker/library/python:3.11-slim

WORKDIR /app

ENV TZ=Asia/Shanghai \
    DEBIAN_FRONTEND=noninteractive \
    # 关键：使用已经验证有对应浏览器版本的镜像
    PLAYWRIGHT_DOWNLOAD_HOST=https://npmmirror.com/mirrors/playwright

RUN ln -snf /usr/share/zoneinfo/$TZ /etc/localtime && echo $TZ > /etc/timezone

RUN sed -i 's/deb.debian.org/mirrors.aliyun.com/g' /etc/apt/sources.list.d/debian.sources \
    && apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    procps \
    tini \
    fonts-noto-cjk \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN python -m pip install --no-cache-dir --timeout 120 --retries 10 -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple \
    && python -c "import pydantic_ai; print('pydantic_ai OK')"

# 固定一个已知有镜像同步的 Playwright 版本
RUN python -m pip install --no-cache-dir --timeout 120 --retries 10 playwright==1.56.0 -i https://pypi.tuna.tsinghua.edu.cn/simple \
    && python -m playwright install-deps chromium \
    && python -m playwright install chromium

COPY . .

EXPOSE 8193

ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["python", "main.py"]
