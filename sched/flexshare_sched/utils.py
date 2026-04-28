# Copyright 2024 FlexShare Authors. All Rights Reserved.
#
# FlexShare 工具函数

import kubernetes_asyncio as kubernetes


async def patch_job_status(obj_api, namespace, name, patch):
    """更新 AdaptDLJob 状态"""
    try:
        return await obj_api.patch_namespaced_custom_object_status(
            "adaptdl.petuum.com", "v1", namespace, "adaptdljobs", name, patch)
    except kubernetes.client.rest.ApiException as exc:
        if exc.status == 404:
            return None
        raise


def get_job_type(job_or_pod):
    """
    获取任务类型（train 或 inference）
    从 annotations 中读取 job_type
    """
    annotations = {}
    if isinstance(job_or_pod, dict):
        annotations = job_or_pod.get("metadata", {}).get("annotations", {})
    else:
        annotations = job_or_pod.metadata.annotations or {}
    return annotations.get("flexshare.io/job-type", "train")


def is_training_job(job_or_pod):
    """判断是否为训练任务"""
    return get_job_type(job_or_pod) == "train"


def is_inference_job(job_or_pod):
    """判断是否为推理任务"""
    return get_job_type(job_or_pod) == "inference"
