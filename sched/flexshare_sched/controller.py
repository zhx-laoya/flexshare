# Copyright 2024 FlexShare Authors. All Rights Reserved.
#
# FlexShare Controller
# 主控制器，负责 Pod 生命周期管理
# 使用 node_name:gpu_id 格式进行细粒度分配

import asyncio
import collections
import copy
import logging
import dateutil.parser
import jsonpatch
import kubernetes_asyncio as kubernetes
from datetime import datetime, timezone
from typing import Dict, List, Tuple, Optional

import flexshare_sched.k8s_templates as templates
import flexshare_sched.config as config

from flexshare_sched.resources import set_default_resources
from flexshare_sched.utils import patch_job_status, is_training_job, is_inference_job
from flexshare_sched.allocator import FlexShareAllocator
from flexshare_sched.policy.utils import GPUInfo

LOG = logging.getLogger(__name__)
LOG.setLevel(logging.DEBUG)


class FlexShareController:
    """
    FlexShare 主控制器
    
    职责：
    1. 监听 AdaptDLJob 和 Pod 变化
    2. 管理训练任务的 Pod 生命周期
    3. 管理推理任务的 Pod 调度
    4. 使用 node_name:gpu_id 格式进行细粒度 GPU 分配
    """
    
    def __init__(self):
        self._core_api = kubernetes.client.CoreV1Api()
        self._objs_api = kubernetes.client.CustomObjectsApi()
        self._custom_resource = ("adaptdl.petuum.com", "v1", "", "adaptdljobs")
        self._queue = asyncio.Queue()
        self._inference_queue = asyncio.PriorityQueue()  # (creation_ts_iso, namespace, name)
        self._inference_queue_set = set()  # 去重：记录已在队列中的 (namespace, name)
        self._allocator = FlexShareAllocator()
    
    async def run(self):
        """启动控制器"""
        LOG.info("启动 FlexShare Controller")
        
        await asyncio.gather(
            self._watch_jobs(),
            self._watch_pods(),
            self._watch_inference_jobs(),
            self._watch_inference_pods(),
            self._sync_worker(),
            self._inference_sync_worker(),
            self._allocator.run()
        )
    
    async def _watch_jobs(self):
        """监听 AdaptDLJob 变化（所有命名空间）"""
        async with kubernetes.watch.Watch() as watch:
            while True:
                try:
                    async for event in watch.stream(
                        self._objs_api.list_cluster_custom_object,
                        "adaptdl.petuum.com", "v1", "adaptdljobs",
                        timeout_seconds=60
                    ):
                        job = event["object"]
                        job_name = job["metadata"]["name"]
                        namespace = job["metadata"]["namespace"]
                        
                        if is_training_job(job):
                            await self._queue.put(("train", namespace, job_name))
                except Exception as e:
                    LOG.error(f"监听 AdaptDLJob 异常: {e}")
                    await asyncio.sleep(5)

    async def _watch_pods(self):
        """监听训练任务 Pod 变化（所有命名空间）"""
        async with kubernetes.watch.Watch() as watch:
            while True:
                try:
                    async for event in watch.stream(
                        self._core_api.list_pod_for_all_namespaces,
                        label_selector="adaptdl/job",
                        timeout_seconds=60
                    ):
                        pod = event["object"]
                        job_name = pod.metadata.labels.get("adaptdl/job")
                        namespace = pod.metadata.namespace
                        
                        if job_name:
                            await self._queue.put(("train", namespace, job_name))
                except Exception as e:
                    LOG.error(f"监听训练 Pod 异常: {e}")
                    await asyncio.sleep(5)

    async def _watch_inference_jobs(self):
        """监听 InferenceJob 变化（所有命名空间）"""
        async with kubernetes.watch.Watch() as watch:
            while True:
                try:
                    async for event in watch.stream(
                        self._objs_api.list_cluster_custom_object,
                        "adaptdl.petuum.com", "v1", "inferencejobs",
                        timeout_seconds=60
                    ):
                        job = event["object"]
                        namespace = job["metadata"]["namespace"]
                        name = job["metadata"]["name"]
                        creation_ts = job["metadata"].get(
                            "creationTimestamp", "")
                        key = (namespace, name)
                        if key not in self._inference_queue_set:
                            self._inference_queue_set.add(key)
                            await self._inference_queue.put(
                                (creation_ts, namespace, name))
                
                except Exception as e:
                    LOG.error(f"_watch_inference_jobs 异常: {e}", exc_info=True)
                    await asyncio.sleep(5)
    
    async def _watch_inference_pods(self):
        """监听推理任务的 Pod 变化（所有命名空间），确保 Pod 完成后能立即触发同步"""
        async with kubernetes.watch.Watch() as watch:
            while True:
                try:
                    async for event in watch.stream(
                        self._core_api.list_pod_for_all_namespaces,
                        label_selector="flexshare/job-type=inference",
                        timeout_seconds=60
                    ):
                        pod = event["object"]
                        job_name = pod.metadata.labels.get("flexshare/job")
                        if job_name:
                            namespace = pod.metadata.namespace
                            creation_ts = pod.metadata.creation_timestamp.isoformat() \
                                if pod.metadata.creation_timestamp else ""
                            await self._inference_queue.put(
                                (creation_ts, namespace, job_name))
                except Exception as e:
                    LOG.error(f"_watch_inference_pods 异常: {e}", exc_info=True)
                    await asyncio.sleep(5)
    
    async def _sync_worker(self):
        """训练任务同步工作线程"""
        while True:
            item = await self._queue.get()
            job_type, namespace, name = item
            
            try:
                if job_type == "train":
                    await self._sync_training_job(namespace, name)
            except Exception as e:
                LOG.error(f"同步任务 {namespace}/{name} 失败: {e}", exc_info=True)
            
            self._queue.task_done()
    
    async def _inference_sync_worker(self):
        """推理任务同步工作协程，队列按任务创建时间排序（越早提交越先处理）"""

        async def _periodic_rescan():
            """每 30 秒把所有仍处于 Pending 且无 allocation 的推理任务重新入队，
            防止 GPU 不足时首次分配失败后任务永久卡住。
            重新入队时仍使用任务原始创建时间作为优先级，保证 FCFS 顺序。
            使用去重 set 避免同一任务重复入队导致队列膨胀。"""
            while True:
                await asyncio.sleep(30)
                try:
                    job_list = await self._objs_api.list_cluster_custom_object(
                        "adaptdl.petuum.com", "v1", "inferencejobs")
                    for job in job_list.get("items", []):
                        status = job.get("status", {})
                        if status.get("phase", "Pending") == "Pending" \
                                and not status.get("gpuAllocation"):
                            ns = job["metadata"]["namespace"]
                            name = job["metadata"]["name"]
                            key = (ns, name)
                            if key not in self._inference_queue_set:
                                creation_ts = job["metadata"].get(
                                    "creationTimestamp", "")
                                self._inference_queue_set.add(key)
                                await self._inference_queue.put(
                                    (creation_ts, ns, name))
                                LOG.debug(f"Re-enqueued pending inference job "
                                          f"{ns}/{name} (creation_ts={creation_ts})")
                except Exception as e:
                    LOG.warning(f"Error in inference rescan: {e}")

        asyncio.ensure_future(_periodic_rescan())
        while True:
            (_, namespace, name) = await self._inference_queue.get()
            try:
                await self._sync_inference_job(namespace, name)
            except Exception as e:
                LOG.error(f"同步推理任务 {namespace}/{name} 失败: {e}", exc_info=True)
            finally:
                # 处理完毕后从去重 set 中移除，允许后续事件重新入队
                self._inference_queue_set.discard((namespace, name))
                self._inference_queue.task_done()
    
    async def _sync_training_job(self, namespace: str, job_name: str):
        """
        同步训练任务状态
        
        allocation 格式为 ["node1:gpu0", "node1:gpu1", ...] 
        """
        current_ts = datetime.now(timezone.utc)
        
        job, pods = await self._get_job_and_pods(namespace, job_name)
        
        if job is None:
            await self._delete_pods(pods)
            return
        
        job["status"] = collections.ChainMap({}, job.get("status", {}))
        
        # allocation 现在是 full_id 格式
        allocation = job["status"].get("allocation", [])
        phase = job["status"].setdefault("phase", "Pending")
        replicas = job["status"].get("replicas", 0)
        
        # 解析 allocation 为 (node_name, gpu_id) 列表
        parsed_allocation = self._parse_allocation(allocation)
        
        # LOG.debug(f"同步任务 {namespace}/{job_name}, phase={phase}, allocation={allocation}, pods={len(pods)}")

        completion_status = self._detect_completion(pods)
        if completion_status:
            job["status"].update(completion_status)
            job["status"].setdefault("completionTimestamp", current_ts)
            job["status"]["allocation"] = []
            await self._delete_pods([p for p in pods if p.status.phase != "Failed"])
        
        elif phase == "Pending":
            if allocation and not pods:
                # LOG.debug(f"任务 {namespace}/{job_name} 进入 Starting 状态,allocation: {allocation}")
                job["status"]["phase"] = "Starting"
                # LOG.debug(f"任务 {namespace}/{job_name} 没有 Starting 状态,allocation: {allocation}")
        
        elif phase == "Starting":
            if self._detect_restart_full_id(pods, allocation) or not allocation:
                job["status"]["phase"] = "Stopping"
            elif allocation and not pods:
                job["status"]["group"] = job["status"].get("group", -1) + 1
                group = job["status"]["group"]
                
                # 获取每个 GPU 的 MPS 值和推理时间
                mps_values, inference_time_values = await self._get_allocation_mps_full_id(allocation)
                
                for rank, full_id in enumerate(allocation):
                    node_name, gpu_id = GPUInfo.parse_full_id(full_id)
                    mps = mps_values.get(full_id, config.DEFAULT_MPS)
                    inference_time = inference_time_values.get(full_id, 0.0)
                    
                    await self._create_training_pod(
                        job["metadata"],
                        job["spec"]["template"],
                        allocation, group, rank, 
                        node_name, gpu_id, mps, inference_time
                    )
            elif len(pods) != len(allocation):
                job["status"]["phase"] = "Stopping"
            elif self._count_ready_pods(pods) == len(allocation):
                job["status"]["phase"] = "Running"
        
        elif phase == "Running":
            if self._detect_restart_full_id(pods, allocation) or not pods:
                job["status"]["phase"] = "Stopping"
            # 检查是否需要因为 MPS 变化而重启
            elif job["status"].get("restartReason") == "MPS_CHANGED":
                LOG.info(f"检测到 MPS 变化，任务 {namespace}/{job_name} 进入 Stopping 状态")
                job["status"]["phase"] = "Stopping"
                job["status"]["restartReason"] = None  # 清除重启原因
                job["status"]["restartTimestamp"] = None  # 清除重启时间戳

        elif phase == "Stopping":
            if pods:
                await self._delete_pods(pods)
            else:
                job["status"]["phase"] = "Pending"
        
        # 更新副本数
        if allocation:
            job["status"]["replicas"] = len(allocation)
            job["status"]["readyReplicas"] = self._count_ready_pods(pods)
        else:
            job["status"]["allocation"] = None
            job["status"]["replicas"] = None
            job["status"]["readyReplicas"] = None
        
        patch = {"status": {k: v for k, v in job["status"].maps[0].items()
                           if v != job["status"].maps[1].get(k)}}
        
        if patch["status"]:
            LOG.info(f"更新 {job_name} 状态: {patch}")
            await patch_job_status(self._objs_api, namespace, job_name, patch)
    
    async def _sync_inference_job(self, namespace: str, job_name: str):
        """
        同步推理任务状态
        
        简单的状态机：
        - Pending: 等待 Pod 创建
        - Running: Pod 正在运行
        - Succeeded: Pod 成功完成
        - Failed: Pod 失败
        """
        current_ts = datetime.now(timezone.utc)
        
        job, pods = await self._get_inference_job_and_pods(namespace, job_name)
        
        if job is None:
            # Job 被删除，清理 Pod
            await self._delete_pods(pods)
            # 释放 GPU 分配
            self._allocator.release_inference_job(namespace, job_name)
            return
        
        job["status"] = collections.ChainMap({}, job.get("status", {}))
        
        phase = job["status"].setdefault("phase", "Pending")
        gpu_allocation = job["status"].get("gpuAllocation")
        
        # 检查 Pod 完成状态
        completion_status = {"phase": "Succeeded"}
        if len(pods) == 0:
            completion_status = {"phase": "unknown"}
        for pod in pods :
            if pod.status.phase not in ["Succeeded"] :
                completion_status = {"phase": "unknown"}
                break

        if completion_status == {"phase": "Succeeded"}:
            job["status"].update(completion_status)
            job["status"].setdefault("completionTimestamp", current_ts)
            # 释放 GPU 分配
            self._allocator.release_inference_job(namespace, job_name)
            job["status"]["gpuAllocation"] = None
            await self._delete_pods([p for p in pods if p.status.phase != "Failed"])
        
        elif phase == "Pending":
            if not pods:
                # 分配 GPU 并创建 Pod
                gpu = await self._allocator.allocate_inference_job(namespace, job_name)
                
                if gpu:
                    job["status"]["phase"] = "Starting"
                    job["status"]["gpuAllocation"] = gpu.full_id
                    # 计算等待时间（秒）= 分配成功时刻 - Job 创建时间
                    creation_ts = dateutil.parser.isoparse(
                        job["metadata"]["creationTimestamp"])
                    waiting_s = round((current_ts - creation_ts).total_seconds(), 2)
                    job["status"]["waitingTimeS"] = waiting_s
                    LOG.info(f"InferenceJob {job_name} waiting time: {waiting_s} s")
                    
                    # 创建推理 Pod
                    await self._create_inference_pod(
                        job["metadata"],
                        job["spec"]["template"],
                        gpu.node_name,
                        gpu.gpu_id,
                        gpu.mps,
                        gpu.node_ip
                    )
                else:
                    LOG.warning(f"无法为推理任务 {namespace}/{job_name} 分配 GPU")
        
        elif phase == "Starting":
            if pods:
                # 检查 Pod 是否就绪
                if self._count_ready_pods(pods) > 0:
                    job["status"]["phase"] = "Running"
        
        elif phase == "Running":
            if not pods or any(p.status.phase in ["Succeeded", "Failed"] for p in pods):
                # Pod 已结束或消失，等待状态更新
                pass
        
        # 更新状态
        patch = {"status": {k: v for k, v in job["status"].maps[0].items()
                           if v != job["status"].maps[1].get(k)}}
        
        if patch["status"]:
            LOG.info(f"更新 InferenceJob {job_name} 状态: {patch}")
            await self._patch_inference_job_status(namespace, job_name, patch)
            # 状态发生变化且任务未完成时，立即重新入队以快速推进状态机，
            # 避免因去重 set 导致后续 watch 事件被丢弃而卡住几十秒
            new_phase = patch["status"].get("phase", phase)
            if new_phase not in ("Succeeded", "Failed"):
                creation_ts = job["metadata"].get("creationTimestamp", "")
                await self._inference_queue.put(
                    (creation_ts, namespace, job_name))
    
    def _parse_allocation(self, allocation: List[str]) -> List[Tuple[str, int]]:
        """
        解析 allocation 为 (node_name, gpu_id) 列表
        
        支持两种格式：
        - 新格式: ["node1:gpu0", "node1:gpu1"]
        - 旧格式: ["node1", "node2"] (兼容)
        """
        parsed = []
        for item in allocation:
            if ":" in item:
                node_name, gpu_id = GPUInfo.parse_full_id(item)
                parsed.append((node_name, gpu_id))
            else:
                LOG.info(f"ERROR!!!!! 使用旧格式 GPU 分配: {item}")
                # 旧格式，默认 gpu0
                parsed.append((item, 0))
        return parsed
    
    async def _get_allocation_mps_full_id(self, allocation: List[str]) -> Tuple[Dict[str, int], Dict[str, float]]:
        """
        获取分配 GPU 的 MPS 值和推理时间
        
        Args:
            allocation: full_id 列表 ["node1:gpu0", ...]
        
        Returns:
            (mps_map, inference_time_map)
            mps_map: {full_id: mps_value}
            inference_time_map: {full_id: inference_time}
        """
        mps_map = {}
        inference_time_map = {}
        for gpu in self._allocator._gpu_cache:
            if gpu.full_id in allocation:
                mps_map[gpu.full_id] = gpu.mps
                inference_time_map[gpu.full_id] = gpu.inference_time
        return mps_map, inference_time_map
    
    async def _get_job_and_pods(self, namespace: str, name: str,
                               max_retries: int = 3, retry_delay: float = 2.0):
        """获取 Job 和关联的 Pods（带重试）"""
        last_exc = None
        for attempt in range(1, max_retries + 1):
            try:
                pods = await self._core_api.list_namespaced_pod(
                    namespace, label_selector=f"adaptdl/job={name}",
                    _request_timeout=15
                )
                pods = pods.items

                try:
                    job = await self._objs_api.get_namespaced_custom_object(
                        "adaptdl.petuum.com", "v1", namespace, "adaptdljobs", name,
                        _request_timeout=15
                    )
                except kubernetes.client.rest.ApiException as exc:
                    if exc.status == 404:
                        return None, pods
                    raise

                return job, pods
            except kubernetes.client.rest.ApiException:
                raise  # 4xx 错误不重试
            except Exception as exc:
                last_exc = exc
                LOG.warning(f"_get_job_and_pods {namespace}/{name} 第 {attempt} 次失败: {exc}")
                # 针对底层的死连接/半开连接卡死问题，进行彻底缓解：重建 API 客户端
                if "Response payload is not completed" in str(exc) or "Payload" in str(exc):
                    LOG.info("检测到底层连接异常，尝试重建 Kubernetes API 客户端...")
                    self._core_api = kubernetes.client.CoreV1Api()
                    self._objs_api = kubernetes.client.CustomObjectsApi()
                    
                if attempt < max_retries:
                    await asyncio.sleep(retry_delay * attempt)
        LOG.error(f"_get_job_and_pods {namespace}/{name} 重试 {max_retries} 次后仍失败: {last_exc}")
        raise last_exc
    
    async def _get_inference_job_and_pods(self, namespace: str, name: str,
                                         max_retries: int = 3, retry_delay: float = 2.0):
        """获取 InferenceJob 和关联的 Pods（带重试）"""
        last_exc = None
        for attempt in range(1, max_retries + 1):
            try:
                pods = await self._core_api.list_namespaced_pod(
                    namespace, label_selector=f"flexshare/job={name},flexshare/job-type=inference",
                    _request_timeout=15
                )
                pods = pods.items

                try:
                    job = await self._objs_api.get_namespaced_custom_object(
                        "adaptdl.petuum.com", "v1", namespace, "inferencejobs", name,
                        _request_timeout=15
                    )
                except kubernetes.client.rest.ApiException as exc:
                    if exc.status == 404:
                        return None, pods
                    raise

                return job, pods
            except kubernetes.client.rest.ApiException:
                raise
            except Exception as exc:
                last_exc = exc
                LOG.warning(f"_get_inference_job_and_pods {namespace}/{name} 第 {attempt} 次失败: {exc}")
                # 针对底层的死连接/半开连接卡死问题，进行彻底缓解：重建 API 客户端
                if "Response payload is not completed" in str(exc) or "Payload" in str(exc):
                    LOG.info("检测到底层连接异常，尝试重建 Kubernetes API 客户端...")
                    self._core_api = kubernetes.client.CoreV1Api()
                    self._objs_api = kubernetes.client.CustomObjectsApi()
                    
                if attempt < max_retries:
                    await asyncio.sleep(retry_delay * attempt)
        LOG.error(f"_get_inference_job_and_pods {namespace}/{name} 重试 {max_retries} 次后仍失败: {last_exc}")
        raise last_exc
    
    async def _patch_inference_job_status(self, namespace: str, name: str, patch: dict):
        """更新 InferenceJob 状态"""
        try:
            await self._objs_api.patch_namespaced_custom_object_status(
                "adaptdl.petuum.com", "v1", namespace, "inferencejobs", name, patch
            )
        except Exception as e:
            LOG.error(f"更新 InferenceJob 状态失败: {e}")
    
    def _count_ready_pods(self, pods) -> int:
        """统计就绪的 Pod 数量"""
        count = 0
        for pod in pods:
            if pod.status.container_statuses:
                if all(s.ready for s in pod.status.container_statuses):
                    count += 1
        return count
    
    def _detect_completion(self, pods) -> dict:
        """检测任务是否完成"""
        if not pods:
            return {}
        
        for pod in pods:
            replicas = int(pod.metadata.annotations.get("adaptdl/replicas", 0))
            if len(pods) != replicas or pod.status.phase != "Succeeded":
                break
        else:
            return {"phase": "Succeeded"}
        
        def any143(pod):
            if not pod.status.container_statuses:
                return False
            for status in pod.status.container_statuses:
                if (status.state.terminated and
                        status.state.terminated.exit_code == 143):
                    return True
            return False

        for pod in pods:
            if pod.status.phase == "Unknown":
                # This can happen if there's something wrong with the node
                # or kubelet assigned to this pod.
                LOG.warning("Unknown status for pod %s", pod.metadata.name)
            elif pod.status.phase != "Failed":
                continue
            if pod.status.reason == "UnexpectedAdmissionError":
                # This can happen if a non-AdaptDL pod claims the node's
                # resources before this pod could bind to that node.
                LOG.warning("UnexpectedAdmissionError for pod %s: %s",
                            pod.metadata.name, pod.status.message)
            elif str(pod.status.reason).startswith("Outof"):
                # we might be temporarily out of pods on this node
                LOG.warning(f"Pod {pod.metadata.name} is {pod.status.reason} "
                            f"on {pod.spec.node_name}")
            elif (pod.metadata.deletion_timestamp is not None
                                  or any143(pod)):
                # This pod was intentionally terminated.
                LOG.warning(f"Pod {pod.metadata.name} terminated")
            else:
                return {"phase": "Failed", "reason": "PodFailure",
                        "message": f"{pod.metadata.name} {pod.status.phase}"}
        
        return {}
    
    def _detect_restart_full_id(self, pods, allocation: List[str]) -> bool:
        """
        检测是否需要重启（使用 full_id 格式）
        
        Args:
            pods: Pod 列表
            allocation: full_id 列表 ["node1:gpu0", ...]
        """
        for pod in pods:
            replicas = int(pod.metadata.annotations.get("adaptdl/replicas", 0))
            rank = int(pod.metadata.annotations.get("adaptdl/rank", 0))
            
            # 检查副本数是否一致
            if replicas != len(allocation):
                return True
            
            # 检查分配是否一致
            if rank < len(allocation):
                expected_full_id = allocation[rank]
                
                # 从 annotations 获取 Pod 的实际 GPU 分配
                actual_full_id = pod.metadata.annotations.get("flexshare/gpu-full-id")
                
                if actual_full_id:
                    if actual_full_id != expected_full_id:
                        return True
                else:
                    # 兼容旧格式
                    actual_node = pod.metadata.annotations.get("adaptdl/node", "")
                    expected_node, _ = GPUInfo.parse_full_id(expected_full_id)
                    
                    if actual_node != expected_node:
                        return True
        
        return False
    
    async def _delete_pods(self, pods):
        """删除 Pod 列表"""
        if not pods:
            return
        
        tasks = []
        names = []
        
        for pod in pods:
            if not pod.metadata.deletion_timestamp:
                tasks.append(
                    self._core_api.delete_namespaced_pod(
                        pod.metadata.name, pod.metadata.namespace
                    )
                )
                names.append(pod.metadata.name)
        
        if tasks:
            LOG.info(f"删除 Pods: {names}")
            await asyncio.gather(*tasks, return_exceptions=True)
    
    async def _create_training_pod(
        self,
        job_metadata: dict,
        pod_template: dict,
        allocation: List[str],
        group: int,
        rank: int,
        node_name: str,
        gpu_id: int,
        mps: int,
        inference_time: float = 0.0
    ):
        """
        创建训练任务 Pod
        
        Args:
            job_metadata: Job 元数据
            pod_template: Pod 模板
            allocation: GPU 分配列表 (full_id 格式)
            group: Pod 组号
            rank: Pod 排名
            node_name: 目标节点名
            gpu_id: GPU ID
            mps: MPS 百分比
            inference_time: 推理任务的总延迟时间（秒）
        """
        full_id = f"{node_name}:gpu{gpu_id}"
        
        # 深拷贝模板
        pod = copy.deepcopy(pod_template)
        pod["apiVersion"] = "v1"
        pod["kind"] = "Pod"
        
        # 设置元数据
        pod.setdefault("metadata", {})
        pod["metadata"]["name"] = f"{job_metadata['name']}-{job_metadata['uid'][:8]}-{group}-{rank}"
        
        pod["metadata"].setdefault("labels", {})
        pod["metadata"]["labels"]["adaptdl"] = "true"
        pod["metadata"]["labels"]["adaptdl/job"] = job_metadata["name"]
        pod["metadata"]["labels"]["flexshare/job-type"] = "train"
        
        pod["metadata"]["ownerReferences"] = templates.owner_reference_template(
            job_metadata["namespace"],
            job_metadata["name"],
            job_metadata["uid"],
            kind="AdaptDLJob"
        )
        
        pod["metadata"].setdefault("annotations", {})
        pod["metadata"]["annotations"]["adaptdl/replicas"] = str(len(allocation))
        pod["metadata"]["annotations"]["adaptdl/group"] = str(group)
        pod["metadata"]["annotations"]["adaptdl/rank"] = str(rank)
        pod["metadata"]["annotations"]["adaptdl/node"] = node_name
        # 新增：存储 GPU 分配信息
        pod["metadata"]["annotations"]["flexshare/gpu-id"] = str(gpu_id)
        pod["metadata"]["annotations"]["flexshare/gpu-full-id"] = full_id
        pod["metadata"]["annotations"]["flexshare.io/gpu-ids"] = str(gpu_id)
        # 新增：job-name
        pod["metadata"]["annotations"]["flexshare.io/job-type"] = "train"
        pod["metadata"]["annotations"]["flexshare.io/job-name"] = job_metadata["name"]
        # 新增：MPS 信息
        pod["metadata"]["annotations"]["flexshare.io/mps"] = str(mps)
        # 设置节点选择器
        pod["spec"].setdefault("nodeSelector", {})
        pod["spec"]["nodeSelector"]["kubernetes.io/hostname"] = node_name
        pod["spec"]["hostname"] = f"{job_metadata['name']}-{group}-{rank}"
        pod["spec"]["restartPolicy"] = "Never"
        
        # 添加共享内存卷
        pod["spec"].setdefault("volumes", [])
        pod["spec"]["volumes"].append({
            "name": "adaptdl-shm",
            "hostPath": {
                "path": "/dev/shm",
                "type": "Directory"
            }
        })
        
        # 设置资源和环境变量
        pod["spec"] = set_default_resources(pod["spec"])
        
        # 更新资源请求为特定的 GPU
        gpu_resource_name = f"{config.GPU_RESOURCE_PREFIX}{gpu_id}"
        
        for container in pod["spec"]["containers"]:
            # 更新 GPU 资源请求
            container.setdefault("resources", {})
            container["resources"].setdefault("requests", {})
            container["resources"].setdefault("limits", {})
            
            # 移除通用 GPU 资源请求，添加特定 GPU 请求
            for key in list(container["resources"]["requests"].keys()):
                if key.startswith(config.GPU_RESOURCE_PREFIX):
                    del container["resources"]["requests"][key]
            for key in list(container["resources"]["limits"].keys()):
                if key.startswith(config.GPU_RESOURCE_PREFIX):
                    del container["resources"]["limits"][key]
            
            container["resources"]["requests"][gpu_resource_name] = "1"
            container["resources"]["limits"][gpu_resource_name] = "1"
            
            # 设置 volume mounts
            container.setdefault("volumeMounts", [])
            container["volumeMounts"].append({
                "name": "adaptdl-shm",
                "mountPath": "/dev/shm"
            })
            
            container.setdefault("env", [])
            
            # 环境变量
            env_vars = [
                ("ADAPTDL_JOB_ID", f"{job_metadata['namespace']}/{job_metadata['name']}"),
                ("ADAPTDL_MASTER_PORT", str(47000 + group)),
                ("ADAPTDL_NUM_NODES", str(len(set(a.split(":")[0] for a in allocation)))),
                ("ADAPTDL_NUM_RESTARTS", str(group)),
                ("ADAPTDL_NUM_REPLICAS", str(len(allocation))),
                ("ADAPTDL_REPLICA_RANK", str(rank)),
                ("ADAPTDL_SUPERVISOR_URL", config.get_supervisor_url()),
                # FlexShare 特有环境变量
                ("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", str(mps)),
                ("FLEXSHARE_GPU_ID", str(gpu_id)),
                ("FLEXSHARE_GPU_FULL_ID", full_id),
                ("FLEXSHARE_INFERENCE_TIME", str(inference_time)),
            ]
            
            for name, value in env_vars:
                container["env"].append({"name": name, "value": value})
        
        # 创建 Pod
        await self._core_api.create_namespaced_pod(
            job_metadata["namespace"], pod
        )
        
        LOG.info(f"创建 Pod: {pod['metadata']['name']} on {full_id} with MPS={mps}, inference_time={inference_time}")
    
    async def _create_inference_pod(
        self,
        job_metadata: dict,
        pod_template: dict,
        node_name: str,
        gpu_id: int,
        mps: int,
        node_ip: str
    ):
        """
        创建推理任务 Pod
        
        Args:
            job_metadata: Job 元数据
            pod_template: Pod 模板
            node_name: 目标节点名
            gpu_id: GPU ID
            mps: MPS 百分比
        """
        full_id = f"{node_name}:gpu{gpu_id}"
        
        # 深拷贝模板
        pod = copy.deepcopy(pod_template)
        pod["apiVersion"] = "v1"
        pod["kind"] = "Pod"
        
        # 设置元数据
        pod.setdefault("metadata", {})
        pod["metadata"]["name"] = f"{job_metadata['name']}-{job_metadata['uid'][:8]}"
        
        pod["metadata"].setdefault("labels", {})
        pod["metadata"]["labels"]["flexshare"] = "true"
        pod["metadata"]["labels"]["flexshare/job"] = job_metadata["name"]
        pod["metadata"]["labels"]["flexshare/job-type"] = "inference"
        
        pod["metadata"]["ownerReferences"] = templates.owner_reference_template(
            job_metadata["namespace"],
            job_metadata["name"],
            job_metadata["uid"],
            kind="InferenceJob"
        )
        
        pod["metadata"].setdefault("annotations", {})
        pod["metadata"]["annotations"]["flexshare/gpu-id"] = str(gpu_id)
        pod["metadata"]["annotations"]["flexshare/gpu-full-id"] = full_id
        pod["metadata"]["annotations"]["flexshare.io/gpu-ids"] = str(gpu_id)
        pod["metadata"]["annotations"]["flexshare.io/job-name"] = job_metadata["name"]
        pod["metadata"]["annotations"]["flexshare.io/job-type"] = "inference"
        pod["metadata"]["annotations"]["flexshare.io/mps"] = str(mps)
        
        # 设置节点选择器
        pod["spec"].setdefault("nodeSelector", {})
        pod["spec"]["nodeSelector"]["kubernetes.io/hostname"] = node_name
        pod["spec"]["restartPolicy"] = "Never"
        
        # 设置资源和环境变量
        pod["spec"] = set_default_resources(pod["spec"])
        
        # 更新资源请求为特定的 GPU
        gpu_resource_name = f"{config.GPU_RESOURCE_PREFIX}{gpu_id}"
        
        for container in pod["spec"]["containers"]:
            # 更新 GPU 资源请求
            container.setdefault("resources", {})
            container["resources"].setdefault("requests", {})
            container["resources"].setdefault("limits", {})
            
            # 移除通用 GPU 资源请求，添加特定 GPU 请求
            for key in list(container["resources"]["requests"].keys()):
                if key.startswith(config.GPU_RESOURCE_PREFIX):
                    del container["resources"]["requests"][key]
            for key in list(container["resources"]["limits"].keys()):
                if key.startswith(config.GPU_RESOURCE_PREFIX):
                    del container["resources"]["limits"][key]
            
            container["resources"]["requests"][gpu_resource_name] = "1"
            container["resources"]["limits"][gpu_resource_name] = "1"
            
            container.setdefault("env", [])
            
            # 环境变量
            env_vars = [
                ("CUDA_MPS_ACTIVE_THREAD_PERCENTAGE", str(mps)),
                ("FLEXSHARE_GPU_ID", str(gpu_id)),
                ("Local_GPU_ID", str(gpu_id)),
                ("NODE_IP", node_ip),
                ("FLEXSHARE_GPU_FULL_ID", full_id),
                ("FLEXSHARE_JOB_NAME", job_metadata["name"]),
                ("FLEXSHARE_JOB_TYPE", "inference"),
            ]
            
            for name, value in env_vars:
                container["env"].append({"name": name, "value": value})
        
        # 创建 Pod
        await self._core_api.create_namespaced_pod(
            job_metadata["namespace"], pod
        )
        
        LOG.info(f"创建推理 Pod: {pod['metadata']['name']} on {full_id} with MPS={mps}")


async def main():
    """独立运行 Controller"""
    logging.basicConfig(
        level=logging.debug,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    kubernetes.config.load_incluster_config()
    
    controller = FlexShareController()
    await controller.run()


if __name__ == "__main__":
    asyncio.run(main())


