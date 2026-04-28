# MPS Info Service Dockerfile

FROM python:3.10-slim

WORKDIR /app

# 安装依赖
RUN pip install --no-cache-dir aiohttp "numpy>=1.17" -i https://pypi.tuna.tsinghua.edu.cn/simple

# 复制代码
COPY mps_service.py /app/
COPY gpucolo_controller.py /app/ 

ENV PYTHONUNBUFFERED=1

# 运行服务
CMD ["python", "mps_service.py"]
