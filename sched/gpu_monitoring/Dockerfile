FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

RUN pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
# 安装 Python 依赖
RUN pip install --no-cache-dir aiohttp

# 拷贝代码（假设文件名是 gpu_monitor.py）
COPY gpu_monitor.py /app/gpu_monitor.py

EXPOSE 8091

CMD ["python", "/app/gpu_monitor.py"]
