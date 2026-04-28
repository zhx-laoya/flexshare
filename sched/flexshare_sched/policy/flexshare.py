# Copyright 2024 FlexShare Authors. All Rights Reserved.
#
# FlexShare 动态规划调度策略
# 核心算法：按 MPS 值排序 GPU，使用 DP 最大化总 speedup
# 两阶段调度：
#   第一阶段：所有任务参与 DP，保持原配置的方案不惩罚，变更配置的方案乘重启系数
#            DP 结束后筛掉保持原配置的任务
#   第二阶段：剩余任务正常 DP 分配剩余 GPU
#
# 需求更新：
#   1. 重启惩罚使用 Pollux 动态公式: factor = max(age - num_restarts * delay, 0) / (age + delay)
#   2. speedup_fn 传入 MPS 和 inf_time 参数，取分配 GPU 中最小 MPS 的那张

import logging
import numpy as np
from typing import Dict, List, Tuple, Optional, Set
from dataclasses import dataclass, field

from flexshare_sched.policy.utils import JobInfo, GPUInfo, DPResult

LOG = logging.getLogger(__name__)
LOG.setLevel(logging.INFO)

# 重启延迟惩罚常数（秒）
RESTART_DELAY = 30


class FlexSharePolicy:
    """
    FlexShare 动态规划调度策略
    
    核心思想：
    1. 获取所有 GPU 的 MPS 值，按 MPS 从小到大排序
    2. 两阶段 DP 调度：
       - 第一阶段：所有任务参与，保持原配置不惩罚，变更配置使用 Pollux 动态惩罚
                  结束后筛掉保持原配置的任务（它们继续用原配置）
       - 第二阶段：剩余任务用剩余 GPU 正常 DP
    3. speedup_fn 传入最小 MPS 和对应的 inf_time
    
    DP 状态：
    dp[i][j] = 前 i 个任务使用前 j 张 GPU 的最大 effective_speedup
    
    转移方程：
    dp[i][j] = max(
        dp[i-1][j],  # 不给任务 i 分配 GPU
        dp[i-1][k-1] + effective_speedup(i, k..j)  # 给任务 i 分配第 k 到第 j 张 GPU
    )
    
    重启惩罚公式（Pollux）：
    factor = max(age - num_restarts * delay, 0) / (age + delay)
    """
    
    def __init__(self, restart_delay: float = RESTART_DELAY):
        """
        Args:
            restart_delay: 重启延迟惩罚常数（秒），默认 30
        """
        self.restart_delay = restart_delay
    
    def optimize(
        self,
        jobs: Dict[Tuple[str, str], JobInfo],
        gpus: List[GPUInfo],
        prev_allocations: Dict[Tuple[str, str], List[str]] = None
    ) -> DPResult:
        """
        执行两阶段 DP 调度算法
        
        Args:
            jobs: 待调度的训练任务 {(namespace, name): JobInfo}
            gpus: 可用的 GPU 列表（已标记 has_training/has_inference）
            prev_allocations: 上一轮的分配结果 {job_key: ["node1:gpu0", ...]}
        
        Returns:
            DPResult: 分配结果
        """
        if not jobs or not gpus:
            return DPResult(allocations={}, total_speedup=0.0, pending_jobs=list(jobs.keys()) if jobs else [])
        
        prev_allocations = prev_allocations or {}
        
        # 更新每个 job 的当前 GPU 分配
        for job_key, job_info in jobs.items():
            if job_key in prev_allocations:
                job_info.current_gpus = prev_allocations[job_key]
        
        # 过滤出可用于训练的 GPU
        # 保留：没有训练任务的 GPU，或者被待调度任务占用的 GPU
        scheduled_job_keys = set(jobs.keys())
        available_gpus = []
        for gpu in gpus:
            if not gpu.has_training:
                available_gpus.append(gpu)
            elif gpu.training_job_key in scheduled_job_keys:
                available_gpus.append(gpu)
        
        LOG.info(f"可用 GPU: {len(available_gpus)}/{len(gpus)}")
        
        # 按 MPS 从小到大排序
        sorted_gpus = sorted(available_gpus, key=lambda g: g.mps)
        
        # 按创建时间排序（FIFO）
        sorted_jobs = sorted(jobs.items(), key=lambda x: x[1].creation_timestamp)
        
        LOG.info(f"任务数: {len(sorted_jobs)}, GPU 数: {len(sorted_gpus)}")
        
        # ========== 第一阶段：所有任务参与 DP，考虑重启惩罚 ==========
        LOG.info("=" * 40)
        LOG.info("第一阶段 DP：考虑重启惩罚")
        
        phase1_result, phase1_kept_jobs = self._dp_with_restart_penalty(
            sorted_jobs, sorted_gpus, prev_allocations
        )
        
        LOG.info(f"第一阶段结果: {len(phase1_result)} 个任务分配")
        LOG.info(f"保持原配置的任务: {len(phase1_kept_jobs)} 个")
        for job_key in phase1_kept_jobs:
            LOG.info(f"  保持: {job_key} -> {prev_allocations.get(job_key, [])}")
        
        # 收集保持原配置的任务使用的 GPU
        kept_gpu_ids = set()
        final_allocations = {}
        
        for job_key in phase1_kept_jobs:
            if job_key in prev_allocations:
                kept_gpu_ids.update(prev_allocations[job_key])
                # 将保持原配置的任务加入最终结果（需要转换为 GPUInfo）
                gpu_list = []
                for full_id in prev_allocations[job_key]:
                    for gpu in sorted_gpus:
                        if gpu.full_id == full_id:
                            gpu_list.append(gpu)
                            break
                if gpu_list:
                    # 按 MPS 从小到大排序，确保 rank 0 是 MPS 最小的 GPU
                    gpu_list.sort(key=lambda g: g.mps)
                    final_allocations[job_key] = gpu_list
        
        # ========== 第二阶段：剩余任务用剩余 GPU 正常 DP ==========
        remaining_jobs = [(k, v) for k, v in sorted_jobs if k not in phase1_kept_jobs]
        remaining_gpus = [g for g in sorted_gpus if g.full_id not in kept_gpu_ids]
        
        LOG.info("=" * 40)
        LOG.info(f"第二阶段 DP：{len(remaining_jobs)} 个任务，{len(remaining_gpus)} 张 GPU")
        
        if remaining_jobs and remaining_gpus:
            phase2_result = self._dp_normal(remaining_jobs, remaining_gpus)
            final_allocations.update(phase2_result)
        
        # 计算总 speedup（使用最小 MPS GPU 的参数）
        total_speedup = 0.0
        for job_key, gpu_list in final_allocations.items():
            job_info = jobs[job_key]
            # 获取最小 MPS 的 GPU（GPU 列表已按 MPS 排序）
            if gpu_list:
                min_mps_gpu = min(gpu_list, key=lambda g: g.mps)
                min_mps = min_mps_gpu.mps
                inf_time = min_mps_gpu.inference_time
            else:
                min_mps = 100
                inf_time = 0.0
            
            try:
                speedup = job_info.speedup_fn(len(gpu_list), len(gpu_list), 
                                              mps=min_mps, inf_time=inf_time)
                # LOG.info(f"计算 {job_key} ---- {gpu_list} 的 speedup: {speedup:.4f} (MPS={min_mps}, inf_time={inf_time})")
                total_speedup += speedup
            except Exception as e:
                # 兼容旧接口
                try:
                    speedup = job_info.speedup_fn(len(gpu_list), len(gpu_list))
                    total_speedup += speedup
                except:
                    LOG.warning(f"计算任务 {job_key} 的 speedup 失败，使用默认值")
                    total_speedup += len(gpu_list) * 0.9
        
        # 未分配的任务
        allocated_keys = set(final_allocations.keys())
        pending_jobs = [k for k in jobs.keys() if k not in allocated_keys]
        
        LOG.info("=" * 40)
        LOG.info(f"最终结果: 分配 {len(final_allocations)} 个任务, "
                 f"总 speedup={total_speedup:.4f}, 待分配 {len(pending_jobs)} 个")
        
        for job_key, gpu_list in final_allocations.items():
            LOG.info(f"  {job_key}: {[g.full_id for g in gpu_list]}")
        
        return DPResult(
            allocations=final_allocations,
            total_speedup=total_speedup,
            pending_jobs=pending_jobs
        )
    
    def _dp_with_restart_penalty(
        self,
        sorted_jobs: List[Tuple[Tuple[str, str], JobInfo]],
        sorted_gpus: List[GPUInfo],
        prev_allocations: Dict[Tuple[str, str], List[str]]
    ) -> Tuple[Dict[Tuple[str, str], List[GPUInfo]], Set[Tuple[str, str]]]:
        """
        第一阶段 DP：考虑重启惩罚
        
        - 保持原配置的方案：使用原始 speedup
        - 变更配置的方案：speedup × factor（Pollux 动态惩罚）
        
        Pollux 惩罚公式: factor = max(age - num_restarts * delay, 0) / (age + delay)
        
        Returns:
            (allocations, kept_jobs): 分配结果和保持原配置的任务集合
        """
        n_jobs = len(sorted_jobs)
        n_gpus = len(sorted_gpus)
        
        if n_jobs == 0 or n_gpus == 0:
            return {}, set()
        
        # 构建 GPU full_id 到索引的映射
        gpu_id_to_idx = {g.full_id: i for i, g in enumerate(sorted_gpus)}
        
        NEG_INF = float('-inf')
        
        # DP 表: dp[i][j] = (max_speedup, allocation_dict, kept_set)
        # kept_set: 在此方案中保持原配置的任务集合
        dp = [[None for _ in range(n_gpus + 1)] for _ in range(n_jobs + 1)]
        dp[0][0] = (0.0, {}, set())
        
        for j in range(n_gpus + 1):
            dp[0][j] = (0.0, {}, set())
        
        for i in range(1, n_jobs + 1):
            job_key, job_info = sorted_jobs[i - 1]
            speedup_fn = job_info.speedup_fn
            max_replicas = min(job_info.max_replicas, n_gpus)
            current_gpu_set = set(job_info.current_gpus)
            
            # 计算 Pollux 动态惩罚系数
            age = job_info.age
            num_restarts = job_info.num_restarts
            delay = self.restart_delay
            # factor = max(age - num_restarts * delay, 0) / (age + delay)
            restart_factor = max(age - num_restarts * delay, 0.0) / (age + delay) if (age + delay) > 0 else 0.0
            
            for j in range(n_gpus + 1):
                best_speedup = NEG_INF
                best_alloc = None
                best_kept = None
                
                # 选项 1: 不给任务 i 分配 GPU
                if dp[i - 1][j] is not None:
                    prev_speedup, prev_alloc, prev_kept = dp[i - 1][j]
                    if prev_speedup > best_speedup:
                        best_speedup = prev_speedup
                        best_alloc = prev_alloc.copy()
                        best_kept = prev_kept.copy()
                
                # 选项 2: 给任务 i 分配第 k 到第 j 张 GPU
                for k in range(1, j + 1):
                    num_gpus = j - k + 1
                    
                    if num_gpus > max_replicas:
                        continue
                    if num_gpus < job_info.min_replicas:
                        continue
                    
                    if dp[i - 1][k - 1] is None:
                        continue
                    
                    prev_speedup, prev_alloc, prev_kept = dp[i - 1][k - 1]
                    
                    # 获取分配的 GPU（已按 MPS 从小到大排序）
                    allocated_gpus = sorted_gpus[k - 1:j]
                    new_gpu_ids = set(g.full_id for g in allocated_gpus)
                    
                    # 获取最小 MPS 的 GPU（第一张，因为已排序）
                    min_mps_gpu = allocated_gpus[0]
                    min_mps = min_mps_gpu.mps
                    inf_time = min_mps_gpu.inference_time
                    
                    # 计算 speedup，传入 mps 和 inf_time
                    try:
                        raw_speedup = speedup_fn(num_gpus, num_gpus, mps=min_mps, inf_time=inf_time)
                    except Exception as e:
                        # 兼容旧接口
                        try:
                            raw_speedup = speedup_fn(num_gpus, num_gpus)
                        except:
                            raw_speedup = num_gpus * 0.9
                    
                    # 判断是否保持原配置
                    is_same_config = (new_gpu_ids == current_gpu_set)
                    
                    if is_same_config:
                        # 保持原配置，不惩罚
                        effective_speedup = raw_speedup
                        new_kept = prev_kept | {job_key}
                    else:
                        # 变更配置，使用 Pollux 动态惩罚系数
                        effective_speedup = raw_speedup * restart_factor
                        new_kept = prev_kept.copy()
                    
                    total_speedup = prev_speedup + effective_speedup
                    
                    if total_speedup > best_speedup:
                        best_speedup = total_speedup
                        best_alloc = prev_alloc.copy()
                        best_alloc[job_key] = allocated_gpus
                        best_kept = new_kept
                
                if best_speedup > NEG_INF:
                    dp[i][j] = (best_speedup, best_alloc, best_kept)
        
        # 找到最优解
        best_result = (0.0, {}, set())
        for j in range(n_gpus + 1):
            if dp[n_jobs][j] is not None:
                speedup, alloc, kept = dp[n_jobs][j]
                if speedup > best_result[0]:
                    best_result = (speedup, alloc, kept)
        
        return best_result[1], best_result[2]
    
    def _dp_normal(
        self,
        sorted_jobs: List[Tuple[Tuple[str, str], JobInfo]],
        sorted_gpus: List[GPUInfo]
    ) -> Dict[Tuple[str, str], List[GPUInfo]]:
        """
        第二阶段 DP：正常分配，不考虑重启惩罚
        speedup_fn 传入最小 MPS 和对应的 inf_time
        """
        n_jobs = len(sorted_jobs)
        n_gpus = len(sorted_gpus)
        
        if n_jobs == 0 or n_gpus == 0:
            return {}
        
        NEG_INF = float('-inf')
        
        # DP 表: dp[i][j] = (max_speedup, allocation_dict)
        dp = [[None for _ in range(n_gpus + 1)] for _ in range(n_jobs + 1)]
        dp[0][0] = (0.0, {})
        
        for j in range(n_gpus + 1):
            dp[0][j] = (0.0, {})
        
        for i in range(1, n_jobs + 1):
            job_key, job_info = sorted_jobs[i - 1]
            speedup_fn = job_info.speedup_fn
            max_replicas = min(job_info.max_replicas, n_gpus)
            
            for j in range(n_gpus + 1):
                best_speedup = NEG_INF
                best_alloc = None
                
                # 选项 1: 不给任务 i 分配 GPU
                if dp[i - 1][j] is not None:
                    prev_speedup, prev_alloc = dp[i - 1][j]
                    if prev_speedup > best_speedup:
                        best_speedup = prev_speedup
                        best_alloc = prev_alloc.copy()
                
                # 选项 2: 给任务 i 分配第 k 到第 j 张 GPU
                for k in range(1, j + 1):
                    num_gpus = j - k + 1
                    
                    if num_gpus > max_replicas:
                        continue
                    if num_gpus < job_info.min_replicas:
                        continue
                    
                    if dp[i - 1][k - 1] is None:
                        continue
                    
                    prev_speedup, prev_alloc = dp[i - 1][k - 1]
                    
                    # 获取分配的 GPU（已按 MPS 从小到大排序）
                    allocated_gpus = sorted_gpus[k - 1:j]
                    
                    # 获取最小 MPS 的 GPU（第一张，因为已排序）
                    min_mps_gpu = allocated_gpus[0]
                    min_mps = min_mps_gpu.mps
                    inf_time = min_mps_gpu.inference_time
                    
                    # 计算 speedup，传入 mps 和 inf_time
                    try:
                        speedup = speedup_fn(num_gpus, num_gpus, mps=min_mps, inf_time=inf_time)
                        # LOG.info(f"计算 {job_key} ---- {allocated_gpus} 的 speedup: {speedup:.4f} (MPS={min_mps}, inf_time={inf_time})")
                    except Exception as e:
                        # 兼容旧接口
                        try:
                            speedup = speedup_fn(num_gpus, num_gpus)
                        except:
                            speedup = num_gpus * 0.9
                    
                    total_speedup = prev_speedup + speedup
                    
                    if total_speedup > best_speedup:
                        best_speedup = total_speedup
                        best_alloc = prev_alloc.copy()
                        best_alloc[job_key] = allocated_gpus
                
                if best_speedup > NEG_INF:
                    dp[i][j] = (best_speedup, best_alloc)
        
        # 找到最优解
        best_result = (0.0, {})
        for j in range(n_gpus + 1):
            if dp[n_jobs][j] is not None:
                speedup, alloc = dp[n_jobs][j]
                if speedup > best_result[0]:
                    best_result = (speedup, alloc)
        
        return best_result[1]
        
        return best_result[1]
    
    def allocate_inference(
        self,
        gpus: List[GPUInfo],
        training_allocations: Dict[Tuple[str, str], List[GPUInfo]]
    ) -> Optional[GPUInfo]:
        """
        为推理任务分配 GPU
        
        策略：
        在候选 GPU 中按优先级选择：
        1. 优先选择没有训练任务的 GPU
        2. 如果候选 GPU 都有训练任务，优先选择其对应训练任务副本数更小的 GPU
        
        约束：每张 GPU 最多一个推理任务
        """
        if not gpus:
            return None
        
        # 过滤出可用于推理的 GPU
        available_gpus = [g for g in gpus if g.is_available_for_inference()]
        
        if not available_gpus:
            # LOG.warning("没有可用于推理任务的 GPU")
            return None 

        # 先尝试从“无训练任务”的 GPU 中选择。
        no_training_gpus = [g for g in available_gpus if not g.has_training]
        if no_training_gpus:
            return no_training_gpus[0]

        # 所有候选 GPU 都有训练任务时：优先训练副本数更小的 GPU。
        # training_allocations 里记录了训练任务当前占用 GPU 列表，其长度即副本数。
        # 若异常缺失映射，使用无穷大作为副本数，降低该 GPU 被选中的优先级。
        def get_training_replicas(gpu: GPUInfo) -> float:
            if not gpu.training_job_key:
                return float('inf')
            if gpu.training_job_key not in training_allocations:
                return float('inf')
            return float(len(training_allocations[gpu.training_job_key]))

        return min(available_gpus, key=lambda g: get_training_replicas(g))


