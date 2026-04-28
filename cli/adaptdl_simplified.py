#!/usr/bin/env python3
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
AdaptDL 简化版命令行工具
移除了 Docker 镜像构建和 TensorBoard 功能
保留了作业提交、日志查看、文件复制等核心功能
"""

import argparse
import json
import kubernetes
import os
import subprocess
import sys
import time
import traceback
import uuid
from datetime import datetime, timezone

# 直接导入 PVC 相关函数，不需要 proxy 模块
from adaptdl_cli.pvc import get_storageclass, create_pvc, create_copy_pod


def submit(args, remaining):
    """
    提交 AdaptDL 作业到 Kubernetes 集群（简化版）
    
    参数:
        args: 命令行参数对象,包含以下属性:
            - jobfile: AdaptDLJob 资源文件路径
            - name: 作业名称
            - image: Docker 镜像地址
            - checkpoint_storage_class: 检查点存储类
            - checkpoint_storage_size: 检查点存储大小
        remaining (list): 传递给容器的额外参数
        
    说明:
        该函数执行以下步骤:
        1. 读取并修改 AdaptDLJob 资源定义
        2. 使用指定的 Docker 镜像
        3. 配置持久卷声明(PVC)用于检查点存储
        4. 创建作业和相关资源
    """
    # 确定 AdaptDLJob 资源文件路径
    jobfile = args.jobfile
    if not os.path.exists(jobfile):
        raise SystemExit(f"错误: 找不到作业文件 {jobfile}")
    
    # 使用 kubectl 进行资源文件的预处理(dry-run)
    resource = subprocess.check_output(
        ["kubectl", "create", "--dry-run", "-f", jobfile, "-o", "json"]
    )
    resource = json.loads(resource.decode())
    
    # 获取 Pod 规格配置
    pod_spec = resource["spec"]["template"]["spec"]
    
    # 设置容器镜像为用户指定的镜像
    if args.image:
        pod_spec["containers"][0]["image"] = args.image
    else:
        # 检查是否已经在 YAML 中指定了镜像
        if not pod_spec["containers"][0].get("image"):
            raise SystemExit("错误: 必须通过 --image 参数或在 YAML 文件中指定 Docker 镜像")
    
    # 设置容器启动参数
    if remaining:
        pod_spec["containers"][0]["args"] = remaining
    
    # 如果配置了镜像拉取凭证,添加 imagePullSecrets
    secret = os.getenv("ADAPTDL_IMAGE_PULL_SECRET")
    if secret:
        pod_spec["imagePullSecrets"] = [{"name": secret}]

    # 如果指定了作业名称,设置 generateName
    if args.name is not None:
        resource["metadata"]["generateName"] = args.name + "-"

    # 获取当前 Kubernetes 上下文和命名空间
    context = kubernetes.config.list_kube_config_contexts()[1]
    namespace = context["context"].get("namespace", "default")

    # 配置检查点和共享存储的持久卷
    volume_name = "adaptdl-pvc"
    pvc_name = "adaptdl-pvc-{}".format(str(uuid.uuid4()))  # 生成唯一的 PVC 名称
    volume = {
        "name": volume_name,
        "persistentVolumeClaim": {
            "claimName": pvc_name,
        },
    }
    
    # 为每个容器挂载检查点和共享目录
    for container in pod_spec["containers"]:
        volume_mounts = container.setdefault("volumeMounts", [])
        
        # 挂载检查点目录
        volume_mounts.append(
            {
                "name": volume_name,
                "mountPath": "/adaptdl/checkpoint",
                "subPath": "adaptdl/checkpoint",
            }
        )
        
        # 挂载共享目录
        volume_mounts.append(
            {
                "name": volume_name,
                "mountPath": "/adaptdl/share",
                "subPath": "adaptdl/share",
            }
        )
        
        # 设置环境变量指向检查点和共享目录
        env = container.setdefault("env", [])
        env.extend(
            [
                {
                    "name": "ADAPTDL_CHECKPOINT_PATH",
                    "value": "/adaptdl/checkpoint",
                },
                {"name": "ADAPTDL_SHARE_PATH", "value": "/adaptdl/share"},
            ]
        )

    # 将卷添加到 Pod 规格
    volumes = pod_spec.setdefault("volumes", [])
    volumes.append(volume)

    # 获取存储类配置
    storage_class = get_storageclass(name=args.checkpoint_storage_class)
    
    # 创建 AdaptDLJob 自定义资源
    custom_object_api = kubernetes.client.CustomObjectsApi()
    adaptdljob = custom_object_api.create_namespaced_custom_object(
        "adaptdl.petuum.com", "v1", namespace, "adaptdljobs", resource
    )
    
    # 创建 PVC 并设置 owner，实现级联删除
    create_pvc(name=pvc_name, storage_class=storage_class,
               size=args.checkpoint_storage_size,
               owner_metadata=adaptdljob["metadata"])
    
    print(f"成功提交作业: {adaptdljob['metadata']['name']}")


def cp(args, remaining):
    """
    从 AdaptDL 集群复制文件到本地客户端
    
    参数:
        args: 命令行参数对象,包含以下属性:
            - source: 源路径,格式为 "作业名:远程路径"
            - destination: 本地目标路径
        remaining (list): 未使用的额外参数
        
    工作流程:
        1. 解析源路径,获取作业名和远程路径
        2. 查找作业的 PVC(持久卷声明)
        3. 创建临时 Pod 挂载该 PVC
        4. 使用 kubectl cp 从临时 Pod 复制文件到本地
        5. 清理临时 Pod
    """
    # 解析源路径参数
    source = args.source
    parsed_source = source.split(":")
    
    # 验证源路径格式: "作业名:远程路径"
    assert (
        len(parsed_source) == 2
    ), f"{source} 不是有效的源路径格式，应为 '作业名:远程路径'"
    
    job_name, remote_path = parsed_source
    
    # 验证远程路径必须是绝对路径
    assert (
        remote_path[0] == "/"
    ), "远程路径必须是绝对路径"
    
    local_path = args.destination
    
    # 生成复制作业的唯一标识符
    cp_job_uid = str(uuid.uuid4())[:8]
    
    # 获取 AdaptDLJob 的 JSON 配置
    job_json = subprocess.check_output(
        ["kubectl", "get", "adaptdljobs", job_name, "-o", "json"]
    ).decode()
    job_object = json.loads(job_json)
    
    # 从作业配置中查找 AdaptDL PVC
    for volume in job_object["spec"]["template"]["spec"]["volumes"]:
        if volume["name"] == "adaptdl-pvc":
            pvc_name = volume["persistentVolumeClaim"]["claimName"]
            break
    else:
        # 如果没有找到 AdaptDL PVC,退出
        raise SystemExit(
            f"错误: 作业 {job_name} 没有 AdaptDL 持久卷声明。"
            "无法执行 `adaptdl cp`"
        )
    
    try:
        # 创建临时 Pod 用于文件复制
        core_api = kubernetes.client.CoreV1Api()
        pod = create_copy_pod(pvc_name, cp_job_uid)
        pod_name = pod.metadata.name
        namespace = pod.metadata.namespace
        
        print(f"正在创建临时 Pod {pod_name} 用于文件复制...")
        
        # 等待 Pod 进入运行状态
        while pod.status.phase == "Pending":
            time.sleep(1)
            pod = core_api.read_namespaced_pod_status(
                namespace=namespace, name=pod_name
            )
        
        # 检查 Pod 是否成功运行
        if pod.status.phase != "Running":
            raise RuntimeError(
                f"Pod {pod_name} 处于意外状态: {pod.status.phase}"
            )

        # 使用 kubectl cp 复制文件
        print(f"正在从集群复制文件到本地: {remote_path} -> {local_path}")
        subprocess.check_output(
            [
                "kubectl",
                "cp",
                f"{namespace}/{pod_name}:/adaptdl_pvc{remote_path}",
                local_path,
            ]
        )
        print("文件复制完成！")

    except Exception:
        # 打印异常信息
        tb = traceback.format_exc()
        print(tb, file=sys.stderr)
        raise SystemExit("文件复制失败，正在清理...")

    finally:
        # 确保清理临时 Pod
        try:
            print(f"正在清理临时 Pod {pod_name}...")
            api = kubernetes.client.CoreV1Api()
            api.delete_namespaced_pod(namespace=namespace, name=pod_name)
        except Exception:
            # 如果清理失败,打印错误信息
            tb = traceback.format_exc()
            print(tb, file=sys.stderr)
            raise SystemExit(
                f"清理失败，请手动删除 Pod {pod_name}"
            )


def logs(args, remaining):
    """
    查看 AdaptDLJob 的日志输出
    
    参数:
        args: 命令行参数对象,包含以下属性:
            - jobname: 要查看日志的作业名称
        remaining (list): 传递给 kubectl logs 的额外参数
        
    说明:
        - 使用 kubectl logs 命令查看标签为 "adaptdl/job=作业名" 的所有 Pod 的日志
        - 持续运行直到用户按 Ctrl-C 中断
        - 如果发生异常,会等待 2 秒后重试
    """
    while True:
        try:
            # 使用 kubectl logs 查看作业相关的所有 Pod 日志
            subprocess.check_call(
                ["kubectl", "logs", "-l", f"adaptdl/job={args.jobname}"]
                + remaining
            )
        except KeyboardInterrupt:
            # 用户按 Ctrl-C 退出
            return
        except Exception:
            # 发生其他异常,打印错误信息并重试
            traceback.print_exc()
            print("按 CTRL-C 退出...")
            time.sleep(2)


def ls(args, remaining):
    """
    列出所有 AdaptDLJob 的状态信息
    
    参数:
        args: 命令行参数对象
        remaining (list): 未使用的额外参数
        
    显示信息:
        - Name: 作业名称
        - Status: 作业状态(Running, Succeeded, Failed 等)
        - Start(UTC): 作业开始时间(UTC 时区)
        - Runtime: 运行时长
        - Rplc: 副本数(Replicas)
        - Rtrt: 重启次数(Restart)
    """
    def default_ls():
        """获取所有 AdaptDLJob 的信息"""
        all_jobs = {}
        
        # 获取所有 AdaptDLJob 资源
        get_out = subprocess.check_output(
            ["kubectl", "get", "adaptdljobs", "-o", "json"]
        ).decode()
        get_out = json.loads(get_out)

        # 如果没有作业,直接返回
        if len(get_out["items"]) == 0:
            print("没有找到 AdaptDLJob")
            return all_jobs

        # 遍历每个作业
        for v in get_out["items"]:
            # 跳过没有状态信息的作业
            if v["status"] is None:
                continue

            # 解析作业创建时间
            start_time = datetime.strptime(
                v["metadata"]["creationTimestamp"], "%Y-%m-%dT%H:%M:%SZ"
            )

            def adjust(t):
                """调整时间字符串格式"""
                return t[:-3] + t[-2:] if len(t) >= 3 and t[-3] == ":" else t

            # 获取当前时间戳
            current_timestamp = datetime.strptime(
                adjust(
                    v["status"].get(
                        "completionTimestamp",
                        datetime.now(timezone.utc).isoformat(),
                    )
                ),
                "%Y-%m-%dT%H:%M:%S.%f%z",
            )
            
            # 计算运行时长
            run_time = current_timestamp.replace(
                tzinfo=None
            ) - start_time.replace(tzinfo=None)

            # 收集作业信息
            ls_data = {}
            ls_data["start_time"] = start_time
            ls_data["run_time"] = run_time
            ls_data["replicas"] = v["status"].get("replicas", "N/A")
            ls_data["phase"] = v["status"].get("phase")
            ls_data["restart"] = v["status"].get("group", 0)

            all_jobs[v["metadata"]["name"]] = ls_data
        return all_jobs

    # 定义输出格式字符串
    fmt_str = "{:<65}{:<11}{:<14}{:<9}{:<6}{:<6}"

    def print_ls_header():
        """打印表头"""
        print(
            fmt_str.format(
                "Name", "Status", "Start(UTC)", "Runtime", "Rplc", "Rtrt"
            )
        )

    def print_ls_row(k, v):
        """打印单行作业信息"""
        print(
            fmt_str.format(
                k,
                v["phase"],
                str(v["start_time"].strftime("%b-%d %H:%S")),
                str(v["run_time"].seconds // 60) + " min",
                v["replicas"],
                v["restart"],
            )
        )

    # 获取所有作业信息
    ls_values = default_ls()
    
    if not ls_values:
        return
    
    # 打印表头
    print_ls_header()
    
    # 按开始时间排序并打印每个作业的信息
    for k, v in sorted(
        ls_values.items(), key=lambda item: item[1]["start_time"]
    ):
        print_ls_row(k, v)


def delete(args, remaining):
    """
    删除指定的 AdaptDLJob
    
    参数:
        args: 命令行参数对象,包含以下属性:
            - jobname: 要删除的作业名称
        remaining (list): 未使用的额外参数
    """
    try:
        subprocess.check_call(
            ["kubectl", "delete", "adaptdljob", args.jobname]
        )
        print(f"成功删除作业: {args.jobname}")
    except subprocess.CalledProcessError:
        raise SystemExit(f"错误: 删除作业 {args.jobname} 失败")


if __name__ == "__main__":
    """主程序入口"""
    # 创建主参数解析器
    parser = argparse.ArgumentParser(
        description="AdaptDL 简化版命令行工具（无 Docker 构建功能）"
    )
    parser.set_defaults(handler=lambda args, remaining: parser.print_help())

    # 创建子命令解析器
    subparsers = parser.add_subparsers(help="子命令帮助")

    # ============ submit 子命令 ============
    parser_submit = subparsers.add_parser(
        "submit", help="提交作业到 AdaptDL 集群"
    )
    parser_submit.add_argument(
        "-f",
        "--jobfile",
        type=str,
        required=True,
        help="AdaptDLJob 资源文件路径",
    )
    parser_submit.add_argument(
        "-i",
        "--image",
        type=str,
        help="Docker 镜像地址（如果 YAML 中未指定）",
    )
    parser_submit.add_argument(
        "-n", "--name", type=str, help="作业名称前缀"
    )
    parser_submit.add_argument(
        "--checkpoint-storage-size",
        type=str,
        help="检查点存储大小",
        default="1Gi",
    )
    parser_submit.add_argument(
        "--checkpoint-storage-class",
        type=str,
        help="检查点存储类名称",
        default=None,
    )
    parser_submit.set_defaults(handler=submit)

    # ============ logs 子命令 ============
    parser_logs = subparsers.add_parser(
        "logs", help="查看 AdaptDLJob 的日志"
    )
    parser_logs.add_argument(
        "jobname", type=str, help="作业名称"
    )
    parser_logs.set_defaults(handler=logs)

    # ============ ls 子命令 ============
    parser_ls = subparsers.add_parser(
        "ls", help="列出所有 AdaptDLJob 的状态"
    )
    parser_ls.set_defaults(handler=ls)

    # ============ cp 子命令 ============
    parser_cp = subparsers.add_parser(
        "cp", help="从集群复制文件到本地"
    )
    parser_cp.add_argument(
        "source",
        type=str,
        help="源路径，格式: <作业名>:<远程路径>",
    )
    parser_cp.add_argument(
        "destination",
        type=str,
        help="本地目标路径",
    )
    parser_cp.set_defaults(handler=cp)

    # ============ delete 子命令 ============
    parser_delete = subparsers.add_parser(
        "delete", help="删除指定的 AdaptDLJob"
    )
    parser_delete.add_argument(
        "jobname", type=str, help="作业名称"
    )
    parser_delete.set_defaults(handler=delete)

    # 处理命令行参数中的 "--" 分隔符
    if "--" in sys.argv:
        remaining = []
        idx = sys.argv.index("--")
        sys.argv.pop(idx)
        while len(sys.argv) > idx:
            remaining.append(sys.argv.pop(idx))
        args = parser.parse_args()
    else:
        args, remaining = parser.parse_known_args()

    # 加载 Kubernetes 配置
    try:
        kubernetes.config.load_kube_config()
    except Exception as e:
        raise SystemExit(f"错误: 无法加载 Kubernetes 配置: {e}")
    
    try:
        # 调用对应子命令的处理函数
        args.handler(args, remaining)
    except KeyboardInterrupt:
        print("\n操作已取消")
    except kubernetes.client.rest.ApiException as exc:
        # Kubernetes API 异常处理
        result = json.loads(exc.body)
        print(
            "Kubernetes API 错误 - {}: {}".format(
                result.get("reason"),
                result.get("message"),
            ),
            file=sys.stderr,
        )
        exit(1)

