# Copyright 2024 FlexShare Authors. All Rights Reserved.
#
# MPS Info Service
# 每个节点部署一个，从共享内存读取 GPU MPS 值并提供 HTTP API
# 集成 GPUColo 控制器

import os
import sys
import struct
import logging
import argparse
from aiohttp import web
from aiohttp.web_log import AccessLogger

# 添加 inference_task 目录到路径
from gpucolo_controller import GPUColoController, ControllerConfig

LOG = logging.getLogger(__name__)
LOG.setLevel(logging.INFO)


# 默认 MPS 值（无推理任务时）
DEFAULT_MPS = 100


class FilteredAccessLogger(AccessLogger):
    def log(self, request, response, time):
        path = request.path.rstrip("/") or "/"
        if request.method == "POST" and path == "/report_latency":
            return
        super().log(request, response, time)


def get_gpu_count():
    """获取节点上的 GPU 数量"""
    # 优先从环境变量获取
    gpu_count = os.environ.get("GPU_COUNT")
    if gpu_count:
        return int(gpu_count)
    
    # 尝试通过 NVIDIA-SMI 获取
    try:
        import subprocess
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True
        )
        if result.returncode == 0:
            return len(result.stdout.strip().split('\n'))
    except Exception:
        pass
    
    # 默认 1 张 GPU
    return 1


# read_mps_from_shm 已废弃，MPS 信息直接从控制器获取


class MPSInfoService:
    """MPS 信息服务 + GPUColo 控制器"""
    
    def __init__(self, host: str = "0.0.0.0", port: int = 8090):
        self.host = host
        self.port = port
        self.node_name = os.environ.get("NODE_NAME", "unknown")
        self.gpu_count = get_gpu_count()
        
        # 为每个 GPU 创建控制器实例
        self.controllers = {}
        for gpu_id in range(self.gpu_count):
            config = ControllerConfig(
                latency_slo=float(os.environ.get("LATENCY_SLO", "0.085")),
                inner_period=4.0,
                outer_period=100.0,
                local_gpu_id=gpu_id
            )
            self.controllers[gpu_id] = GPUColoController(config)
        
        LOG.info(f"MPS Info Service 初始化: node={self.node_name}, "
                 f"gpu_count={self.gpu_count}")
    
    async def handle_healthz(self, request):
        """健康检查"""
        return web.Response(text="OK")
    
    async def handle_mps(self, request):
        """
        获取所有 GPU 的 MPS 信息
        
        Response:
        {
            "node": "node1",
            "gpus": [
                {"gpu_id": 0, "mps": 50, "has_inference": true},
                {"gpu_id": 1, "mps": 100, "has_inference": false}
            ]
        }
        """
        gpus = []
        for gpu_id in range(self.gpu_count):
            controller = self.controllers.get(gpu_id)
            if controller and controller.has_active_inference():
                # 5秒内有延迟报告，说明有推理任务
                mps = controller.get_recommended_mps()
                has_inference = True
                total_inference_time = controller.get_total_inference_time()
            else:
                # 没有推理任务
                mps = DEFAULT_MPS
                has_inference = False
                total_inference_time = 0.0
            
            gpus.append({
                "gpu_id": gpu_id,
                "mps": mps,
                "has_inference": has_inference,
                "total_latency": total_inference_time
            })
        
        return web.json_response({
            "node": self.node_name,
            "gpus": gpus
        })
    
    async def handle_mps_single(self, request):
        """
        获取单个 GPU 的 MPS 信息
        
        URL: /mps/{gpu_id}
        """
        gpu_id = int(request.match_info["gpu_id"])
        
        if gpu_id >= self.gpu_count:
            return web.json_response(
                {"error": f"GPU {gpu_id} not found"},
                status=404
            )

        controller = self.controllers.get(gpu_id)
        if controller and controller.has_active_inference():
            # 5秒内有延迟报告，说明有推理任务
            mps = controller.get_recommended_mps()
            has_inference = True
            total_inference_time = controller.get_total_inference_time()
        else:
            # 没有推理任务
            mps = DEFAULT_MPS
            has_inference = False
            total_inference_time = 0.0
        
        return web.json_response({
            "node": self.node_name,
            "gpu_id": gpu_id,
            "mps": mps,
            "has_inference": has_inference,
            "total_latency": total_inference_time
        })
    
    async def handle_report_latency(self, request):
        """
        接收推理任务上报的延迟
        
        POST /report_latency
        Body: {"gpu_id": 0, "latency": 0.08}
        """
        try:
            data = await request.json()
            gpu_id = int(data.get("gpu_id", 0))
            latency = float(data.get("latency"))
            
            if gpu_id >= self.gpu_count:
                return web.json_response(
                    {"error": f"GPU {gpu_id} not found"},
                    status=404
                )
            
            # 获取对应 GPU 的控制器并记录延迟
            controller = self.controllers.get(gpu_id)
            if controller:
                controller.record_latency(latency)
                LOG.debug(f"GPU {gpu_id} 收到延迟报告: {latency*1000:.2f}ms")
            
            return web.json_response({"status": "ok"})
        
        except Exception as e:
            LOG.error(f"处理延迟报告失败: {e}")
            return web.json_response(
                {"error": str(e)},
                status=400
            )
    
    def run(self):
        """启动服务"""
        # 启动所有 GPU 的控制器
        for gpu_id, controller in self.controllers.items():
            controller.start()
            LOG.info(f"GPU {gpu_id} 控制器已启动")
        
        app = web.Application()
        app.add_routes([
            web.get('/healthz', self.handle_healthz),
            web.get('/mps', self.handle_mps),
            web.get('/mps/{gpu_id}', self.handle_mps_single),
            web.post('/report_latency', self.handle_report_latency),
        ])
        
        LOG.info(f"启动 MPS Info Service: {self.host}:{self.port}")
        web.run_app(
            app,
            host=self.host,
            port=self.port,
            access_log_class=FilteredAccessLogger,
        )


def main():
    parser = argparse.ArgumentParser(description="MPS Info Service")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8090)
    args = parser.parse_args()
    
    logging.basicConfig(
        level=logging.DEBUG,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    service = MPSInfoService(args.host, args.port)
    service.run()


if __name__ == "__main__":
    main()
