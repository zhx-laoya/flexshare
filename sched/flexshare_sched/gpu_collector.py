# 调度器端 GPU 利用率采集器

import os
import csv
import time
import asyncio
import logging
import aiohttp
import kubernetes_asyncio as kubernetes

LOG = logging.getLogger(__name__)

CSV_PATH = os.environ.get("GPU_CSV_PATH", "/tmp/csv-storage/flexshare_gpu_utilization.csv")
INTERVAL = int(os.environ.get("MONITOR_INTERVAL", "60"))
GPU_MONITOR_PORT = 8091


class GPUCollector:
    """从集群所有节点采集 GPU 利用率"""
    
    def __init__(self):
        self.start_time = time.time()
        self._core_api = kubernetes.client.CoreV1Api()
        self._task = None
    
    async def _get_gpu_node_ips(self):
        """获取所有 GPU 节点的 IP"""
        ips = []
        nodes = await self._core_api.list_node()
        for node in nodes.items:
            # 跳过 master 节点
            labels = node.metadata.labels or {}
            if "node-role.kubernetes.io/control-plane" in labels or "node-role.kubernetes.io/master" in labels:
                continue
            for addr in node.status.addresses:
                if addr.type == "InternalIP":
                    ips.append(addr.address)
                    break
        return ips
    
    async def _fetch_util(self, session, node_ip):
        try:
            async with session.get(f"http://{node_ip}:{GPU_MONITOR_PORT}/gpu_util", timeout=aiohttp.ClientTimeout(total=3)) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    return data.get("utilization", 0.0)
        except Exception:
            pass
        return None
    
    async def get_cluster_avg_util(self):
        """获取集群平均 GPU 利用率"""
        nodes = await self._get_gpu_node_ips()
        if not nodes:
            return 0.0
        
        async with aiohttp.ClientSession() as session:
            tasks = [self._fetch_util(session, ip) for ip in nodes]
            results = await asyncio.gather(*tasks)
        
        valid = [r for r in results if r is not None]
        return sum(valid) / len(valid) if valid else 0.0
    
    async def _collect_loop(self):
        os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)
        with open(CSV_PATH, 'w', newline='') as f:
            csv.writer(f).writerow(["time", "avg_gpu_util"])
        
        while True:
            await asyncio.sleep(INTERVAL)
            util = await self.get_cluster_avg_util()
            elapsed = time.time() - self.start_time
            
            with open(CSV_PATH, 'a', newline='') as f:
                csv.writer(f).writerow([f"{elapsed:.1f}", f"{util:.1f}"])
            LOG.info(f"集群 GPU 利用率: {elapsed:.1f}s, {util:.1f}%")
    
    def start(self, loop):
        self._task = loop.create_task(self._collect_loop())
        LOG.info(f"GPU 采集器启动，间隔 {INTERVAL}s，保存至 {CSV_PATH}")
