# filepath: c:\Users\Lenovo\Desktop\adaptdl-master\cli\adaptdl_cli\pvc.py
# Copyright 2020 Petuum, Inc. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
PVC (持久卷声明) 管理模块
提供创建和管理 Kubernetes PersistentVolumeClaim 的功能
用于 AdaptDL 作业的检查点存储和文件复制操作
"""

import kubernetes  # Kubernetes Python 客户端库
import re  # 正则表达式模块

def get_storageclass(name=None):
    """
    获取可用的存储类(StorageClass)
    
    参数:
        name (str, optional): 存储类名称。如果指定,直接返回该存储类;
                            如果为 None,则自动查找支持的默认存储类
    
    返回:
        V1StorageClass: Kubernetes 存储类对象
        
    异常:
        SystemExit: 如果未找到支持的存储类,程序退出
        
    说明:
        - 如果指定了名称,直接读取该存储类
        - 如果未指定名称,遍历所有存储类,查找第一个支持的提供商
        - 支持的提供商定义在 SUPPORTED_PROVISIONERS 常量中
    """
    # 创建 Kubernetes 存储 API 客户端
    api = kubernetes.client.StorageV1Api()
    
    # 如果指定了存储类名称,直接返回
    if name is not None:
        return api.read_storage_class(name)
    
    # 获取集群中所有可用的存储类
    sc_list = api.list_storage_class()
    
    # 遍历所有存储类
    for sc in sc_list.items:
        return sc
    
    # 如果没有找到支持的存储类,退出程序并显示错误信息
    raise SystemExit("Unsupported storageclass from available storageclasses "
                     f"{[sc.metadata.name for sc in sc_list.items]}")


def create_pvc(name=None, storage_class=None, size="100Gi",
               owner_metadata=None):
    """
    创建持久卷声明 (PersistentVolumeClaim, PVC)
    
    参数:
        name (str, optional): PVC 名称。如果为 None,则自动生成名称
        storage_class (V1StorageClass, optional): 存储类对象。如果为 None,使用默认存储类
        size (str): 存储大小,默认为 "100Gi" (100 GB)
        owner_metadata (dict, optional): 所有者资源的元数据,用于设置 OwnerReference
                                        包含 'name' 和 'uid' 键
    
    返回:
        V1PersistentVolumeClaim: 创建的 PVC 对象
        
    说明:
        - PVC 用于为 Pod 提供持久化存储
        - 如果指定了 owner_metadata,PVC 会与所有者资源建立关联,
          当所有者被删除时,PVC 也会被级联删除(垃圾回收)
        - 访问模式设置为 ReadWriteMany,允许多个 Pod 同时读写
    """
    # 获取当前 Kubernetes 上下文和命名空间
    context = kubernetes.config.list_kube_config_contexts()[1]
    namespace = context["context"].get("namespace", "default")
    
    # 创建 Core API 客户端用于操作 PVC
    core_api = kubernetes.client.CoreV1Api()
    
    # 确定使用哪个存储类
    if storage_class is None:
        # 如果未指定,获取默认的支持存储类
        storage_class_name = get_storageclass().metadata.name
    else:
        # 使用指定的存储类
        storage_class_name = storage_class.metadata.name
    
    # 设置所有者引用(OwnerReference)
    # 用于建立资源间的所有权关系,实现级联删除
    if owner_metadata is None:
        # 如果没有所有者,创建空列表
        owner_references = []
    else:
        # 创建所有者引用,指向 AdaptDLJob 资源
        owner_references = [
            kubernetes.client.V1OwnerReference(
                api_version="adaptdl.petuum.com/v1",  # AdaptDL 自定义资源的 API 版本
                kind="AdaptDLJob",                     # 资源类型
                name=owner_metadata["name"],           # 所有者资源名称
                uid=owner_metadata["uid"]              # 所有者资源的唯一标识符
            )
        ]
    
    # 创建 PVC 的元数据对象
    if name is None:
        # 如果未指定名称,使用 generateName 自动生成唯一名称
        metadata = kubernetes.client.V1ObjectMeta(
            namespace=namespace,
            generate_name="adaptdl-pvc-",  # 名称前缀,Kubernetes 会自动添加随机后缀
            owner_references=owner_references
        )
    else:
        # 使用指定的名称
        metadata = kubernetes.client.V1ObjectMeta(
            namespace=namespace,
            name=name,
            owner_references=owner_references
        )
    
    # 创建 PVC 对象
    claim = kubernetes.client.V1PersistentVolumeClaim(
        metadata=metadata,
        spec=kubernetes.client.V1PersistentVolumeClaimSpec(
            storage_class_name=storage_class_name,  # 使用的存储类
            access_modes=["ReadWriteMany"],         # 访问模式:多节点读写
            volume_mode="Filesystem",               # 卷模式:文件系统
            resources=kubernetes.client.V1ResourceRequirements(
                requests={"storage": size}          # 请求的存储大小
            )
        ),
    )
    
    # 在指定命名空间中创建 PVC 并返回
    return core_api.create_namespaced_persistent_volume_claim(
        namespace, claim)


def create_copy_pod(pvc_name, cp_job_uid):
    """
    创建用于文件复制的临时 Pod
    
    参数:
        pvc_name (str): 要挂载的 PVC 名称
        cp_job_uid (str): 复制作业的唯一标识符,用于标签
    
    返回:
        V1Pod: 创建的 Pod 对象
        
    说明:
        - 该 Pod 使用轻量级的 Alpine Linux 镜像
        - Pod 会挂载指定的 PVC,使其内容可访问
        - 使用 sleep 命令保持 Pod 运行,直到文件复制完成
        - Pod 设置了所有者引用,指向 PVC,当 PVC 删除时 Pod 也会被删除
        - 通过标签可以识别和管理这些临时复制 Pod
    """
    # 获取当前 Kubernetes 上下文和命名空间
    context = kubernetes.config.list_kube_config_contexts()[1]
    namespace = context["context"].get("namespace", "default")
    
    # 创建 Core API 客户端
    core_api = kubernetes.client.CoreV1Api()
    
    # 定义卷名称
    volume_name = "adaptdl-pvc"

    # 设置标签,用于标识这是一个复制作业的 Pod
    labels = {"adaptdl/cli-copy": cp_job_uid}

    # 读取 PVC 信息,获取其 UID
    pvc = core_api.read_namespaced_persistent_volume_claim(pvc_name, namespace)
    pvc_uid = pvc.metadata.uid

    # 创建 Pod 的元数据
    metadata = {
        "namespace": namespace,
        "generateName": "copy-{}".format(pvc_name),  # 自动生成名称,前缀包含 PVC 名称
        "labels": labels,                             # 添加标签用于识别
        "owner_references": [                         # 设置所有者引用
            kubernetes.client.V1OwnerReference(
                api_version="v1",                     # Core API v1
                kind="PersistentVolumeClaim",         # 所有者类型为 PVC
                name=pvc_name,                        # PVC 名称
                uid=pvc_uid                           # PVC 的唯一标识符
            )
        ]
    }

    # 创建容器配置
    container = kubernetes.client.V1Container(
        name="copy-container",                        # 容器名称
        image="alpine",                               # 使用轻量级的 Alpine Linux 镜像
        command=["sleep"],                            # 执行 sleep 命令
        args=["1000000"],                             # 睡眠 1000000 秒(约 11.5 天)
        volume_mounts=[                               # 挂载卷配置
            kubernetes.client.V1VolumeMount(
                name=volume_name,                     # 卷名称
                mount_path="adaptdl_pvc",             # 挂载路径(容器内路径)
            ),
        ],
    )

    # 创建 Pod 对象
    body = kubernetes.client.V1Pod(
        metadata=metadata,
        spec=kubernetes.client.V1PodSpec(
            volumes=[{                                # 定义卷
                "name": volume_name,
                "persistentVolumeClaim": {
                    "claimName": pvc_name             # 引用指定的 PVC
                }
            }],
            containers=[container]                    # 添加容器
        )
    )
    
    # 在指定命名空间中创建 Pod 并返回
    return core_api.create_namespaced_pod(namespace, body)

