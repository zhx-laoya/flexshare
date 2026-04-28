# Copyright 2024 FlexShare Authors. All Rights Reserved.
#
# Supervisor 服务
# 提供训练任务的 hints 上报和 Pod 发现功能

import logging
import kubernetes_asyncio as kubernetes
from aiohttp import web


LOG = logging.getLogger(__name__)
LOG.setLevel(logging.INFO)

# 允许的 hints 字段
SCHED_HINTS = [
    "perfParams",
    "gradParams", 
    "initBatchSize",
    "maxBatchSize",
    "localBszBounds",
    "gradientAccumulation",
    "maxProfiledReplicas",
    "epoch"
]


class Supervisor:
    """
    Supervisor 提供 REST 接口:
    1. /hints: 训练任务上报调度 hints
    2. /discover: 获取任务的所有 Pod IP
    """
    
    def __init__(self, port: int, host: str = "0.0.0.0"):
        self._host = host
        self._port = port
        self._core_api = kubernetes.client.CoreV1Api()
        self._objs_api = kubernetes.client.CustomObjectsApi()
    
    async def _handle_healthz(self, request):
        """健康检查"""
        return web.Response(text="OK")
    
    async def _handle_discover(self, request):
        """
        Pod 发现接口
        长轮询获取任务的所有 Pod IP
        
        URL: /discover/{namespace}/{name}/{group}
        """
        namespace = request.match_info["namespace"]
        name = request.match_info["name"]
        group = request.match_info["group"]
        timeout = int(request.query.get("timeout", "30"))
        
        pod_ip_list = None
        
        async with kubernetes.watch.Watch() as w:
            stream = w.stream(
                self._core_api.list_namespaced_pod,
                namespace,
                label_selector=f"adaptdl/job={name}",
                field_selector="status.podIP!=",
                timeout_seconds=timeout
            )
            
            async for event in stream:
                pod = event["object"]
                
                try:
                    replicas = int(pod.metadata.annotations["adaptdl/replicas"])
                    rank = int(pod.metadata.annotations["adaptdl/rank"])
                    pod_group = pod.metadata.annotations["adaptdl/group"]
                except (KeyError, ValueError, TypeError):
                    continue
                
                if pod_group == group:
                    if pod_ip_list is None:
                        pod_ip_list = [None] * replicas
                    pod_ip_list[rank] = pod.status.pod_ip
                    
                    if all(ip is not None for ip in pod_ip_list):
                        return web.json_response(pod_ip_list)
        
        return web.json_response(status=408)  # Timeout
    
    async def _handle_report(self, request):
        """
        Hints 上报接口
        
        URL: /hints/{namespace}/{name}
        """
        namespace = request.match_info["namespace"]
        name = request.match_info["name"]
        
        hints = await request.json()
        
        # 过滤未知字段
        hints = {k: hints[k] for k in SCHED_HINTS if k in hints}
        
        # 更新 Job 状态
        patch = {"status": {"train": hints}}
        LOG.info(f"Patch AdaptDLJob {namespace}/{name}: {patch}")
        
        await self._objs_api.patch_namespaced_custom_object_status(
            "adaptdl.petuum.com", "v1", namespace, "adaptdljobs", name, patch
        )
        
        return web.Response()
    
    def run(self):
        """启动 Supervisor 服务"""
        app = web.Application()
        app.add_routes([
            web.get('/healthz', self._handle_healthz),
            web.get('/discover/{namespace}/{name}/{group}', self._handle_discover),
            web.put('/hints/{namespace}/{name}', self._handle_report),
        ])
        
        LOG.info(f"启动 Supervisor: {self._host}:{self._port}")
        web.run_app(app, host=self._host, port=self._port)


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="FlexShare Supervisor")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    kubernetes.config.load_incluster_config()
    
    supervisor = Supervisor(args.port, args.host)
    supervisor.run()


if __name__ == "__main__":
    main()
