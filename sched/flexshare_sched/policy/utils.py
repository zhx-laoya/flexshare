# Copyright 2024 FlexShare Authors. All Rights Reserved.
#
# 策略工具类

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable, Tuple, Set
from datetime import datetime


@dataclass
class JobInfo:
    """训练任务信息"""
    name: str                           # 任务名称
    namespace: str                      # 命名空间
    resources: Dict[str, int]           # 每个副本的资源需求
    speedup_fn: Callable                # 加速函数 speedup_fn(num_gpus) -> float
    creation_timestamp: datetime        # 创建时间
    min_replicas: int = 0               # 最小副本数
    max_replicas: int = 64              # 最大副本数

    # 可选属性
    epoch: int = 0                      # 当前 epoch
    num_restarts: int = 0               # 重启次数
    age: float = 0.0                    # 任务年龄（秒）
    
    # 当前分配的 GPU（用于计算重启代价）
    current_gpus: List[str] = field(default_factory=list)  # ["node1:gpu0", "node1:gpu1", ...]

    # 重启代价系数（范围 0-1，越大表示越不愿意重启）
    restart_cost_factor: float = 0.3
    
    @property
    def key(self) -> Tuple[str, str]:
        return (self.namespace, self.name)
    
    def get_current_gpu_set(self) -> Set[str]:
        """获取当前分配的 GPU 集合"""
        return set(self.current_gpus)
    
    def calculate_restart_cost(self, new_gpus: List[str]) -> float:
        """
        计算从当前分配切换到新分配的重启代价
        
        Args:
            new_gpus: 新的 GPU 分配列表 ["node1:gpu0", ...]
        
        Returns:
            重启代价（0 表示无需重启，正值表示有重启代价）
        """
        if not self.current_gpus:
            # 新任务，无重启代价
            return 0.0
        
        current_set = set(self.current_gpus)
        new_set = set(new_gpus)
        
        if current_set == new_set:
            # GPU 分配完全一致，无需重启
            return 0.0
        
        # 计算变化程度
        # 1. GPU 数量变化
        # 2. GPU 位置变化
        overlap = len(current_set & new_set)
        total = max(len(current_set), len(new_set))
        
        # 重启代价 = restart_cost_factor * (1 - overlap_ratio)
        overlap_ratio = overlap / total if total > 0 else 0
        restart_cost = self.restart_cost_factor * (1 - overlap_ratio)
        
        return restart_cost


@dataclass
class GPUInfo:
    """GPU 信息"""
    node_name: str                      # 节点名称
    node_ip: str                        # 节点 IP
    gpu_id: int                         # GPU ID（节点内）
    mps: int = 100                      # MPS 值（0-100）
    has_training: bool = False          # 是否有训练任务
    has_inference: bool = False         # 是否有推理任务
    training_job_key: Optional[Tuple[str, str]] = None  # 占用此 GPU 的训练任务 (namespace, name)
    inference_job_key: Optional[Tuple[str, str]] = None  # 占用此 GPU 的推理任务 (namespace, name)
    inference_time: float = 0.0        # 推理任务的总延迟时间（秒）
    @property
    def resource_name(self) -> str:
        """获取资源名称，如 example.com/gpu0"""
        from flexshare_sched.config import GPU_RESOURCE_PREFIX
        return f"{GPU_RESOURCE_PREFIX}{self.gpu_id}"
    
    @property
    def full_id(self) -> str:
        """获取完整 ID，如 node1:gpu0"""
        return f"{self.node_name}:gpu{self.gpu_id}"
    
    @staticmethod
    def parse_full_id(full_id: str) -> Tuple[str, int]:
        """解析完整 ID，返回 (node_name, gpu_id)"""
        # 格式: "node1:gpu0"
        parts = full_id.split(":")
        node_name = parts[0]
        gpu_id = int(parts[1].replace("gpu", ""))
        return node_name, gpu_id
    
    def is_available_for_training(self) -> bool:
        """检查 GPU 是否可用于训练任务（每张 GPU 只能有一个训练任务）"""
        return not self.has_training
    
    def is_available_for_inference(self) -> bool:
        """检查 GPU 是否可用于推理任务（每张 GPU 只能有一个推理任务）"""
        return not self.has_inference
    
    def __hash__(self):
        return hash(self.full_id)
    
    def __eq__(self, other):
        if isinstance(other, GPUInfo):
            return self.full_id == other.full_id
        return False


@dataclass
class NodeInfo:
    """节点信息"""
    name: str                           # 节点名称
    gpus: List[GPUInfo] = field(default_factory=list)  # GPU 列表
    resources: Dict[str, int] = field(default_factory=dict)  # 其他资源


@dataclass
class Allocation:
    """分配结果"""
    job_key: Tuple[str, str]            # (namespace, name)
    gpu_ids: List[str]                  # 分配的 GPU 完整 ID 列表 ["node1:gpu0", ...]
    mps_values: List[int]               # 每个 GPU 的 MPS 值


@dataclass
class DPResult:
    """DP 算法结果"""
    allocations: Dict[Tuple[str, str], List[GPUInfo]]  # job_key -> GPU 列表
    total_speedup: float                              # 总加速比
    pending_jobs: List[Tuple[str, str]] = field(default_factory=list)  # 未分配的任务
