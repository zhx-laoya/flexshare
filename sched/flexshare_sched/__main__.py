# Copyright 2024 FlexShare Authors. All Rights Reserved.
#
# FlexShare 调度器入口

import asyncio
import logging
import kubernetes_asyncio as kubernetes
import prometheus_client

from flexshare_sched.controller import FlexShareController
from flexshare_sched.gpu_collector import GPUCollector

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

LOG = logging.getLogger(__name__)


def main():
    """主入口函数"""
    LOG.info("=" * 60)
    LOG.info("FlexShare Scheduler 启动")
    LOG.info("=" * 60)
    
    # 加载 K8s 配置
    try:
        kubernetes.config.load_incluster_config()
        LOG.info("使用集群内配置")
    except kubernetes.config.ConfigException:
        LOG.info("使用本地 kubeconfig")
        asyncio.get_event_loop().run_until_complete(
            kubernetes.config.load_kube_config()
        )
    
    # 启动 Prometheus 指标服务
    prometheus_client.start_http_server(9091)
    LOG.info("Prometheus 指标服务启动于端口 9091")
    

    # 创建并运行控制器
    controller = FlexShareController()
    import time 
    time.sleep(2) # 等待一些时间以确保所有组件就绪
    loop = asyncio.get_event_loop()
    # 启动 GPU 利用率采集器
    gpu_collector = GPUCollector()
    gpu_collector.start(loop)
    try:
        loop.run_until_complete(controller.run())
    except KeyboardInterrupt:
        LOG.info("收到中断信号，正在退出...")
    finally:
        loop.close()


if __name__ == "__main__":
    main()
