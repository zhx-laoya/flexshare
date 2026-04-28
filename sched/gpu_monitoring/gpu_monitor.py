# GPU 利用率监控服务 (DaemonSet 端)

import os
import logging
import subprocess
from aiohttp import web

LOG = logging.getLogger(__name__)


def get_local_gpu_util():
    """获取本机 GPU 利用率"""
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0:
            utils = [float(x.strip()) for x in result.stdout.strip().split('\n') if x.strip()]
            return sum(utils) / len(utils) if utils else 0.0
    except Exception as e:
        LOG.warning(f"获取 GPU 利用率失败: {e}")
    return 0.0


async def handle_gpu_util(request):
    return web.json_response({"utilization": get_local_gpu_util()})


async def handle_healthz(request):
    return web.Response(text="OK")


def main():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    app = web.Application()
    app.add_routes([
        web.get('/healthz', handle_healthz),
        web.get('/gpu_util', handle_gpu_util),
    ])
    LOG.info("GPU Monitor Service 启动: 0.0.0.0:8091")
    web.run_app(app, host="0.0.0.0", port=8091)


if __name__ == "__main__":
    main()
