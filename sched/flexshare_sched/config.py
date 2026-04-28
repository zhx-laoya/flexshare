# Copyright 2024 FlexShare Authors. All Rights Reserved.
#
# FlexShare 调度器配置模块

import json
import os

# GPU 资源前缀
GPU_RESOURCE_PREFIX = "example.com/gpu"

# 调度周期（秒），与 GPU-Colo 外层控制周期一致
SCHEDULING_INTERVAL = 100

# MPS Info Service 端口
MPS_SERVICE_PORT = 8090

# Supervisor 端口
SUPERVISOR_PORT = 8080

# 默认 MPS 值（无推理任务时）
DEFAULT_MPS = 100


def get_namespace():
    """获取当前命名空间"""
    ns_path = "/var/run/secrets/kubernetes.io/serviceaccount/namespace"
    if not os.path.exists(ns_path):
        return "default"
    with open(ns_path) as f:
        return f.read()


def get_supervisor_url():
    """获取 Supervisor URL"""
    return os.environ.get("FLEXSHARE_SUPERVISOR_URL", "http://flexshare-supervisor:8080")


def get_supervisor_port():
    """获取 Supervisor 端口"""
    return int(os.environ.get("FLEXSHARE_SUPERVISOR_PORT", SUPERVISOR_PORT))


def get_mps_service_port():
    """获取 MPS Info Service 端口"""
    return int(os.environ.get("MPS_SERVICE_PORT", MPS_SERVICE_PORT))


def get_scheduling_interval():
    """获取调度周期"""
    return int(os.environ.get("SCHEDULING_INTERVAL", SCHEDULING_INTERVAL))


def get_job_default_resources():
    """获取默认资源配置"""
    val = os.getenv("FLEXSHARE_JOB_DEFAULT_RESOURCES")
    return json.loads(val) if val is not None else None


def get_job_patch_pods():
    """获取 Pod 补丁配置"""
    val = os.getenv("FLEXSHARE_JOB_PATCH_PODS")
    return json.loads(val) if val is not None else None


def get_job_patch_containers():
    """获取容器补丁配置"""
    val = os.getenv("FLEXSHARE_JOB_PATCH_CONTAINERS")
    return json.loads(val) if val is not None else None
