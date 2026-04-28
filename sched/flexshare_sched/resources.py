# Copyright 2024 FlexShare Authors. All Rights Reserved.
#
# 资源处理模块

import re
from typing import List, Dict, Union

# 尝试导入 kubernetes，如果失败则定义为 None
try:
    import kubernetes_asyncio as kubernetes
except ImportError:
    kubernetes = None


def _discretize_resource(name, value):
    """将资源值离散化为最小单位"""
    if isinstance(value, str):
        # 处理 CPU 资源（如 "500m", "2"）
        if name == "cpu":
            if value.endswith("m"):
                return int(value[:-1])
            return int(float(value) * 1000)
        # 处理内存资源（如 "1Gi", "500Mi"）
        elif name in ("memory", "ephemeral-storage"):
            units = {"Ki": 1024, "Mi": 1024**2, "Gi": 1024**3, 
                     "Ti": 1024**4, "K": 1000, "M": 1000**2, 
                     "G": 1000**3, "T": 1000**4}
            for suffix, multiplier in units.items():
                if value.endswith(suffix):
                    return int(float(value[:-len(suffix)]) * multiplier)
            return int(value)
        else:
            # GPU 等其他资源
            return int(value)
    return int(value)


def get_node_unrequested(node, pods: List) -> Dict[str, int]:
    """
    获取节点上未被请求的资源
    
    Args:
        node: K8s 节点对象
        pods: 节点上的 Pod 列表
    
    Returns:
        资源名称到未请求数量的映射
    """
    ret = {key: _discretize_resource(key, val)
           for key, val in node.status.allocatable.items()}
    
    for pod in pods:
        if pod.spec.node_name != node.metadata.name:
            continue
        if pod.status.phase in ("Succeeded", "Failed"):
            continue
        for container in pod.spec.containers:
            requests = container.resources.requests or {}
            for key, val in requests.items():
                if key in ret:
                    ret[key] -= _discretize_resource(key, val)
    
    return {key: val for key, val in ret.items() if val > 0}


def get_pod_requests(pod_spec: Union[dict, object]) -> Dict[str, int]:
    """
    获取 Pod 请求的资源总量
    
    Args:
        pod_spec: Pod 规格
    
    Returns:
        资源名称到请求数量的映射
    """
    if not isinstance(pod_spec, dict):
        pod_spec = pod_spec.to_dict() if hasattr(pod_spec, 'to_dict') else {}
    
    pod_requests = {"pods": 1}
    containers = pod_spec.get("containers", [])
    
    for container in containers:
        resources = container.get("resources", {})
        requests = resources.get("requests", {})
        limits = resources.get("limits", {})
        
        # 合并 requests 和 limits
        all_resources = {**limits, **requests}
        
        for key, val in all_resources.items():
            amount = _discretize_resource(key, val)
            pod_requests[key] = pod_requests.get(key, 0) + amount
    
    return {key: val for key, val in pod_requests.items() if val > 0}


def set_default_resources(pod_spec: dict) -> dict:
    """
    为 Pod 设置默认资源
    
    Args:
        pod_spec: Pod 规格
    
    Returns:
        更新后的 Pod 规格
    """
    # 目前不做处理，直接返回
    return pod_spec
