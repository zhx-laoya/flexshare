# Copyright 2024 FlexShare Authors. All Rights Reserved.
#
# FlexShare Allocator
# 负责获取集群状态，调用 DP 策略进行资源分配
# 通过扫描所有 Pod 来确定 GPU 使用情况

import asyncio
import logging
import time
import re
import aiohttp
import dateutil.parser
import kubernetes_asyncio as kubernetes
from datetime import datetime, timezone
from typing import Dict, List, Tuple, Optional, Set

from flexshare_sched.config import (
    GPU_RESOURCE_PREFIX,
    SCHEDULING_INTERVAL,
    DEFAULT_MPS,
    get_scheduling_interval,
    get_mps_service_port
)
from flexshare_sched.policy.flexshare import FlexSharePolicy
from flexshare_sched.policy.utils import JobInfo, GPUInfo, DPResult
from flexshare_sched.policy.speedup import SimpleSpeedupFunction
from flexshare_sched.resources import get_pod_requests, set_default_resources
from flexshare_sched.utils import patch_job_status, is_training_job

LOG = logging.getLogger(__name__)
LOG.setLevel(logging.DEBUG)

# 尝试导入 adaptdl 的 goodput 相关模块
try:
    from adaptdl.goodput import GoodputFunction, PerfParams, GradParams
    from adaptdl.sched_hints import PERF_PARAMS
    from flexshare_sched.policy.speedup import SpeedupFunction
    HAS_ADAPTDL = True
except ImportError:
    HAS_ADAPTDL = False
    LOG.warning("adaptdl 模块未安装，使用简单 speedup 函数")


class FlexShareAllocator:
    """
    FlexShare 资源分配器
    
    职责：
    1. 定期（100s）获取集群状态
    2. 扫描所有 Pod 确定 GPU 使用情况（训练/推理）
    3. 从各节点 MPS Service 获取 GPU MPS 值
    4. 调用两阶段 DP 策略为训练任务分配 GPU
    5. 为推理任务分配 GPU（事件驱动）
    6. 使用 node_name:gpu_id 格式进行细粒度分配
    """
    
    def __init__(self):
        self._core_api = kubernetes.client.CoreV1Api()
        self._objs_api = kubernetes.client.CustomObjectsApi()
        self._policy = FlexSharePolicy()
        self._mps_service_port = get_mps_service_port()
        
        # 缓存
        self._gpu_cache: List[GPUInfo] = []
        self._training_allocations: Dict[Tuple[str, str], List[GPUInfo]] = {}
        self._inference_allocations: Dict[Tuple[str, str], GPUInfo] = {}
        
        # GPU 使用情况映射 {full_id: GPUInfo}
        self._gpu_usage_map: Dict[str, GPUInfo] = {}
    
    async def run(self):
        """主循环：每 100s 执行一次调度"""
        interval = get_scheduling_interval()
        
        while True:
            LOG.info("=" * 60)
            LOG.info("开始调度周期")
            
            try:
                start_time = time.time()
                
                # 1. 发现集群 GPU 并扫描使用情况
                gpus = await self._discover_and_scan_gpus()
                self._gpu_cache = gpus
                self._gpu_usage_map = {g.full_id: g for g in gpus}
                
                LOG.info(f"发现 {len(gpus)} 张 GPU")
                self._log_gpu_status()
                
                # 2. 获取待调度的训练任务和上一轮分配
                jobs, prev_allocations = await self._find_training_jobs()
                LOG.info(f"发现 {len(jobs)} 个训练任务")
                LOG.debug(f"上一轮分配: {prev_allocations}")
                # 3. 执行两阶段 DP 调度
                if jobs and gpus:
                    result = self._policy.optimize(jobs, gpus, prev_allocations)
                    
                    # 转换分配结果为 full_id 格式存储
                    self._training_allocations = result.allocations
                    
                    # 4. 更新分配结果到 K8s
                    await self._update_allocations(result.allocations)
                
                duration = time.time() - start_time
                LOG.info(f"调度周期完成，耗时 {duration:.2f}s")
                
            except Exception as e:
                LOG.error(f"调度周期异常: {e}", exc_info=True)
            
            LOG.info(f"等待 {interval}s 进入下一周期")
            await asyncio.sleep(interval)
    
    def _log_gpu_status(self):
        """日志输出 GPU 状态"""
        for gpu in self._gpu_cache:
            status_parts = [f"{gpu.full_id}: MPS={gpu.mps}"]
            if gpu.has_training:
                status_parts.append(f"training={gpu.training_job_key}")
            if gpu.has_inference:
                status_parts.append(f"inference={gpu.inference_job_key}")
            LOG.info(f"  GPU {', '.join(status_parts)}")
    
    async def allocate_inference_job(self, namespace: str, name: str) -> Optional[GPUInfo]:
        """
        为推理任务分配 GPU（事件驱动调用）
        
        Args:
            namespace: 命名空间
            name: 任务名称
        
        Returns:
            分配的 GPU 信息
        """
        job_key = (namespace, name)
        
        # 检查是否已经分配
        if job_key in self._inference_allocations:
            LOG.info(f"推理任务 {namespace}/{name} 已分配到 {self._inference_allocations[job_key].full_id}")
            return self._inference_allocations[job_key]
        
        # 重新发现并扫描 GPU 使用情况（扫描会将 Completed/Terminating 的推理 Pod 也计入占用）
        self._gpu_cache = await self._discover_and_scan_gpus()
        self._gpu_usage_map = {g.full_id: g for g in self._gpu_cache}
        
        # 同步清理 _inference_allocations 中已不再占用 GPU 的缓存条目
        # （Pod 已被 K8s GC 彻底回收，_scan_pods_for_gpu_usage 不会再标记该 GPU）
        stale_keys = [
            k for k, gpu in self._inference_allocations.items()
            if not self._gpu_usage_map.get(gpu.full_id, gpu).has_inference
        ]
        for k in stale_keys:
            LOG.info(f"清理已过期的推理分配缓存: {k}")
            gpu = self._inference_allocations.pop(k)
            gpu.has_inference = False
            gpu.inference_job_key = None
    
        gpu = self._policy.allocate_inference(
            self._gpu_cache,
            self._training_allocations
        )
        
        if gpu:
            self._inference_allocations[job_key] = gpu
            # 更新 GPU 使用状态
            gpu.has_inference = True
            gpu.inference_job_key = job_key
            LOG.info(f"推理任务 {namespace}/{name} 分配到 {gpu.full_id} (MPS={gpu.mps})")
        else:
            LOG.warning(f"无法为推理任务 {namespace}/{name} 分配 GPU，所有 GPU 都被占用")
        
        return gpu
    
    def release_inference_job(self, namespace: str, name: str):
        """
        释放推理任务占用的 GPU
        
        Args:
            namespace: 命名空间
            name: 任务名称
        """
        job_key = (namespace, name)
        
        if job_key in self._inference_allocations:
            gpu = self._inference_allocations[job_key]
            gpu.has_inference = False
            gpu.inference_job_key = None
            del self._inference_allocations[job_key]
            LOG.info(f"释放推理任务 {namespace}/{name} 的 GPU {gpu.full_id}")
    
    async def _discover_and_scan_gpus(self) -> List[GPUInfo]:
        """
        发现集群中所有 GPU 并扫描使用情况
        
        1. 从节点获取 GPU 列表
        2. 从 MPS Service 获取 MPS 值
        3. 扫描所有 Pod 确定每张 GPU 的训练/推理任务
        """
        # 第一步：发现所有 GPU
        gpus = await self._discover_gpus()
        
        # 第二步：扫描 Pod 更新使用情况
        await self._scan_pods_for_gpu_usage(gpus)
        
        return gpus
    
    async def _discover_gpus(self) -> List[GPUInfo]:
        """
        发现集群中所有 GPU 及其 MPS 值
        """
        gpus = []
        node_list = await self._core_api.list_node()
        
        for node in node_list.items:
            node_name = node.metadata.name
            allocatable = node.status.allocatable or {}
            
            # 查找 example.com/gpu* 资源
            gpu_resources = {k: v for k, v in allocatable.items()
                            if k.startswith(GPU_RESOURCE_PREFIX)}
            
            if not gpu_resources:
                continue
            
            # 获取节点的 MPS 信息
            mps_info = await self._get_node_mps_info(node_name)
            LOG.info(f"节点 {node_name} MPS 信息: {mps_info}")
            for resource_name, count in gpu_resources.items():
                gpu_id = int(resource_name.replace(GPU_RESOURCE_PREFIX, ""))
                
                mps = DEFAULT_MPS
                has_inference = False
                inference_time = 0.0
                if mps_info:
                    for gpu_info in mps_info.get("gpus", []):
                        if gpu_info.get("gpu_id") == gpu_id:
                            mps = gpu_info.get("mps", DEFAULT_MPS)
                            has_inference = gpu_info.get("has_inference", False)
                            inference_time = gpu_info.get("total_latency", 0.0)
                            break

                node_ip = None
                for addr in node.status.addresses:
                    if addr.type == "InternalIP":
                        node_ip = addr.address
                        break
                if not node_ip:
                    LOG.warning(f"_discover_gpus 无法获取节点 {node_name} 的 IP")
                    continue

                gpus.append(GPUInfo(
                    node_name=node_name,
                    gpu_id=gpu_id,
                    mps=mps,
                    has_inference=has_inference,
                    node_ip=node_ip,
                    inference_time=inference_time
                ))
        
        return gpus
    
    async def _scan_pods_for_gpu_usage(self, gpus: List[GPUInfo]):
        """
        扫描所有 Pod 确定 GPU 使用情况
        
        通过检查 Pod 的节点、资源请求、标签和 annotations 来判断
        每张 GPU 被哪个训练/推理任务使用
        
        Args:
            gpus: GPU 列表，将被更新使用状态
        """
        # 构建 GPU 映射
        gpu_map: Dict[str, GPUInfo] = {g.full_id: g for g in gpus}
        
        # 为每个节点构建 GPU ID 到 GPUInfo 的映射
        node_gpu_map: Dict[str, Dict[int, GPUInfo]] = {}
        for gpu in gpus:
            if gpu.node_name not in node_gpu_map:
                node_gpu_map[gpu.node_name] = {}
            node_gpu_map[gpu.node_name][gpu.gpu_id] = gpu
        
        # 扫描所有 Pod
        pod_list = await self._core_api.list_pod_for_all_namespaces()
        
        for pod in pod_list.items:
            # 跳过已彻底终止的 Pod（Succeeded/Failed/Unknown 且无删除时间戳）
            # 对于推理任务：只要 Pod 尚未消失（包括 Running/Starting/Completed/Terminating），
            # 都视为仍占用 GPU，防止同一张卡被重复分配推理任务
            phase = pod.status.phase
            is_terminating = pod.metadata.deletion_timestamp is not None
            annotations = pod.metadata.annotations or {}
            job_type_hint = annotations.get("flexshare.io/job-type", "")

            if job_type_hint == "inference":
                # 推理 Pod：只要还存在于集群（未被 GC 回收），就持续占用 GPU
                # 跳过已彻底结束且不处于 Terminating 的 Pod
                if phase in ("Failed", "Unknown") and not is_terminating:
                    continue
                # Succeeded（Completed）的推理 Pod 如果还未被删除，仍占用 GPU
            else:
                # 训练 Pod：只处理 Running / Starting 状态
                if phase not in ["Running", "Starting"]:
                    continue
            
            # 获取 Pod 所在节点
            node_name = pod.spec.node_name
            if not node_name:
                continue
            
            if node_name not in node_gpu_map:
                continue
            
            # 检查 Pod 是否使用 GPU
            gpu_requests = self._extract_gpu_requests(pod)
            if not gpu_requests:
                continue
            
            # 确定任务类型和 key
            job_type, job_key = self._identify_job(pod)
            if not job_type:
                continue
            
            # 确定使用的 GPU ID
            gpu_ids = self._extract_gpu_ids_from_pod(pod, node_name)
            
            LOG.debug(f"Pod {pod.metadata.namespace}/{pod.metadata.name} 使用 GPU {gpu_ids} 进行 {job_type} 任务")
            # 更新 GPU 使用状态
            for gpu_id in gpu_ids:
                if gpu_id in node_gpu_map[node_name]:
                    gpu = node_gpu_map[node_name][gpu_id]
                    
                    if job_type == "train":
                        gpu.has_training = True
                        gpu.training_job_key = job_key
                        LOG.debug(f"GPU {gpu.full_id} 训练任务: {job_key}")
                    
                    elif job_type == "inference":
                        gpu.has_inference = True
                        gpu.inference_job_key = job_key
                        LOG.debug(f"GPU {gpu.full_id} 推理任务: {job_key}")
    
    def _extract_gpu_requests(self, pod) -> Dict[str, int]:
        """
        从 Pod 提取 GPU 资源请求
        
        Returns:
            {resource_name: quantity}
        """
        gpu_requests = {}
        
        for container in pod.spec.containers:
            requests = container.resources.requests if container.resources else None
            if not requests:
                continue
            
            for resource_name, quantity in requests.items():
                if resource_name.startswith(GPU_RESOURCE_PREFIX):
                    gpu_requests[resource_name] = int(quantity) if isinstance(quantity, (int, float)) else int(str(quantity))
        
        return gpu_requests
    
    def _identify_job(self, pod) -> Tuple[Optional[str], Optional[Tuple[str, str]]]:
        """
        识别 Pod 所属的任务类型和 key
        
        Returns:
            (job_type, job_key) 或 (None, None)
        """
        namespace = pod.metadata.namespace
        labels = pod.metadata.labels or {}
        annotations = pod.metadata.annotations or {}
        
        # 检查 annotations
        if "flexshare.io/job-type" in annotations:
            job_type = annotations["flexshare.io/job-type"]
            job_name = annotations.get("flexshare.io/job-name", pod.metadata.name)
            
            if job_type == "train":
                return "train", (namespace, job_name)
            elif job_type == "inference":
                return "inference", (namespace, job_name)

        
        return None, None
    
    def _extract_gpu_ids_from_pod(self, pod, node_name: str) -> List[int]:
        """
        从 Pod 提取使用的 GPU ID
        
        策略：从资源请求推断（如 example.com/gpu0 -> 0）
        
        Returns:
            GPU ID 列表
        """
        
        # 策略: 从资源请求推断
        gpu_ids = []
        for container in pod.spec.containers:
            requests = container.resources.requests if container.resources else None
            if not requests:
                continue
            
            for resource_name, quantity in requests.items():
                if resource_name.startswith(GPU_RESOURCE_PREFIX):
                    # example.com/gpu0 -> 0
                    match = re.search(r'gpu(\d+)$', resource_name)
                    if match:
                        gpu_ids.append(int(match.group(1)))
        
        return gpu_ids
    
    async def _get_node_mps_info(self, node_name: str) -> Optional[dict]:
        """
        从节点的 MPS Info Service 获取 GPU MPS 信息
        """
        try:
            node = await self._core_api.read_node(node_name)
            node_ip = None
            
            for addr in node.status.addresses:
                if addr.type == "InternalIP":
                    node_ip = addr.address
                    break
            
            if not node_ip:
                LOG.warning(f"无法获取节点 {node_name} 的 IP")
                return None
            
            url = f"http://{node_ip}:{self._mps_service_port}/mps"
            
            async with aiohttp.ClientSession() as session:
                async with session.get(url, timeout=aiohttp.ClientTimeout(total=5)) as resp:
                    if resp.status == 200:
                        return await resp.json()
                    else:
                        LOG.warning(f"MPS Service 请求失败: {resp.status}")
                        return None
        
        except asyncio.TimeoutError:
            LOG.warning(f"MPS Service 请求超时: {node_name}")
            return None
        except Exception as e:
            LOG.warning(f"获取节点 {node_name} MPS 信息失败: {e}")
            return None
    
    async def _find_training_jobs(self) -> Tuple[Dict[Tuple[str, str], JobInfo], Dict[Tuple[str, str], List[str]]]:
        """
        获取所有待调度的训练任务
        
        Returns:
            (jobs, prev_allocations): 
            - jobs: 任务信息 {job_key: JobInfo}
            - prev_allocations: 上一轮分配 {job_key: ["node1:gpu0", ...]}
        """
        job_list = await self._objs_api.list_cluster_custom_object(
            "adaptdl.petuum.com", "v1", "adaptdljobs"
        )
        
        job_infos = {}
        prev_allocations = {}
        current_ts = datetime.now(timezone.utc)
        
        for job in job_list["items"]:
            if not is_training_job(job):
                continue
            
            phase = job.get("status", {}).get("phase")
            if phase not in ["Pending", "Running", "Starting", "Stopping", None]:
                continue
            
            if "placement" in job["spec"]:
                continue
            
            namespace = job["metadata"]["namespace"]
            name = job["metadata"]["name"]
            job_key = (namespace, name)
            
            # 获取上一轮分配并转换为 full_id 格式
            if "allocation" in job.get("status", {}):
                alloc_data = job["status"]["allocation"]
                LOG.debug(f"任务 {namespace}/{name} 上一轮分配数据: {alloc_data}")
                if isinstance(alloc_data, list):
                    if alloc_data and ":" in str(alloc_data[0]):
                        # 已经是 full_id 格式
                        prev_allocations[job_key] = alloc_data
            
            # 解析资源需求
            pod_spec = job["spec"]["template"]["spec"]
            pod_spec = set_default_resources(pod_spec)
            resources = get_pod_requests(pod_spec)
            
            hints = job.get("status", {}).get("train", {})
            
            max_replicas = max(2 * hints.get("maxProfiledReplicas", 0), 1)
            if job["spec"].get("maxReplicas"):
                max_replicas = min(max_replicas, job["spec"]["maxReplicas"])
            min_replicas = job["spec"].get("minReplicas", 0)
            max_replicas = max(max_replicas, min_replicas)
            
            speedup_fn = self._build_speedup_fn(hints)
            
            creation_ts = dateutil.parser.isoparse(
                job["metadata"]["creationTimestamp"]
            )
            
            job_info = JobInfo(
                name=name,
                namespace=namespace,
                resources=resources,
                speedup_fn=speedup_fn,
                creation_timestamp=creation_ts,
                min_replicas=min_replicas,
                max_replicas=max_replicas,
                current_gpus=prev_allocations.get(job_key, [])
            )
            
            job_info.epoch = hints.get("epoch", 0)
            job_info.num_restarts = job.get("status", {}).get("group", 0)
            job_info.age = (current_ts - creation_ts).total_seconds()
            job_info.num_restarts = job.get("status", {}).get("group", 0)
            job_info.age = (current_ts - creation_ts).total_seconds()
            
            job_infos[job_key] = job_info
        
        return job_infos, prev_allocations
    
    def _build_speedup_fn(self, hints: dict):
        """
        根据 hints 构建 speedup 函数
        """
        if not HAS_ADAPTDL:
            return SimpleSpeedupFunction()
        
        if {"perfParams", "initBatchSize"} <= hints.keys():
            try:
                perf_params = PerfParams(*[hints["perfParams"][k]
                                          for k in PERF_PARAMS.keys()])
                
                if "gradParams" in hints:
                    grad_params = GradParams(
                        hints["gradParams"]["norm"],
                        hints["gradParams"]["var"]
                    )
                else:
                    grad_params = GradParams(0.0, 1.0)
                
                goodput_fn = GoodputFunction(
                    perf_params, grad_params, hints["initBatchSize"]
                )
                
                return SpeedupFunction(
                    goodput_fn,
                    hints.get("maxBatchSize"),
                    hints.get("localBszBounds"),
                    hints.get("gradientAccumulation", False)
                )
            except Exception as e:
                LOG.warning(f"构建 SpeedupFunction 失败: {e}")
        
        return SimpleSpeedupFunction()
    
    async def _update_allocations(self, allocations: Dict[Tuple[str, str], List[GPUInfo]]):
        """
        更新任务的 allocation 状态
        
        使用 full_id 格式存储分配信息
        
        Args:
            allocations: {(namespace, name): [GPUInfo, ...]}
        """
        job_list = await self._objs_api.list_cluster_custom_object(
            "adaptdl.petuum.com", "v1", "adaptdljobs"
        )

        # 找到所有namespace下的pod
        pod_list = await self._core_api.list_pod_for_all_namespaces()
        
        for job in job_list["items"]:
            namespace = job["metadata"]["namespace"]
            name = job["metadata"]["name"]
            job_key = (namespace, name)
            
            current_alloc = job.get("status", {}).get("allocation", [])
            
            if job_key in allocations:
                gpu_list = allocations[job_key]
                # 存储 full_id 格式
                new_alloc = [gpu.full_id for gpu in gpu_list]
            else:
                new_alloc = []
            
            # 如果分配有变化，更新状态
            if list(current_alloc) != new_alloc:
                patch = {"status": {"allocation": new_alloc}}
                LOG.info(f"更新 {namespace}/{name} 分配: {new_alloc}")
                await patch_job_status(self._objs_api, namespace, name, patch)
            # 分配没有变化，但需要检查 MPS 是否变化
            else:
                needs_restart = await self._check_mps_changes(namespace, name, new_alloc, pod_list)
                
                if needs_restart:
                    LOG.info(f"任务 {namespace}/{name} 的 MPS 值发生变化，触发重启")
                    # 通过更新 status 来触发 Controller 的重启流程
                    patch = {
                        "status": {
                            "allocation": new_alloc,
                            "restartReason": "MPS_CHANGED",
                            "restartTimestamp": datetime.now(timezone.utc).isoformat()
                        }
                    }
                    await patch_job_status(self._objs_api, namespace, name, patch)
    
    async def _check_mps_changes(
        self, 
        namespace: str, 
        name: str, 
        allocation: List[str],
        pod_list
    ) -> bool:
        """
        检查任务的 Pod 中的 MPS 值是否与当前 GPU 的 MPS 值一致
        
        Args:
            namespace: 命名空间
            name: 任务名
            allocation: 当前分配的 GPU 列表 (full_id 格式)
            pod_list: 所有 Pod 列表
            
        Returns:
            是否需要重启
        """
        # 构建当前 GPU 的 MPS 映射
        current_mps_map = {gpu.full_id: gpu.mps for gpu in self._gpu_cache}
        
        # 遍历该任务的 Pod
        for pod in pod_list.items:
            # 检查是否是该任务的 Pod
            if (pod.metadata.annotations and 
                "flexshare.io/job-name" in pod.metadata.annotations and 
                pod.metadata.annotations["flexshare.io/job-name"] == name and
                pod.metadata.namespace == namespace):
                
                # 只检查 Running 状态的 Pod
                if pod.status.phase != "Running":
                    continue
                
                # 获取 Pod 当前的 MPS 值
                pod_mps = int(pod.metadata.annotations.get("flexshare.io/mps", DEFAULT_MPS))
                
                # 获取 Pod 使用的 GPU
                gpu_full_id = pod.metadata.annotations.get("flexshare/gpu-full-id")
                
                
                if gpu_full_id:
                    # 获取该 GPU 当前的 MPS 值
                    current_mps = current_mps_map.get(gpu_full_id, DEFAULT_MPS)
                    
                    # 如果 MPS 值不一致，需要重启
                    if pod_mps != current_mps:
                        LOG.info(f"Pod {pod.metadata.name} 的 MPS 值不一致: {pod_mps} != {current_mps}")
                        return True
        
        return False
                        

async def main():
    """独立运行 Allocator"""
    logging.basicConfig(
        level=logging.DEBUG,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    kubernetes.config.load_incluster_config()
    
    allocator = FlexShareAllocator()
    await allocator.run()


if __name__ == "__main__":
    asyncio.run(main())


