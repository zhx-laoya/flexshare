#!/bin/bash
# FlexShare 构建和部署脚本

set -e

REGISTRY=${REGISTRY:-""}
TAG=${TAG:-"latest"}

echo "========================================"
echo "FlexShare Scheduler 构建脚本"
echo "========================================"

# 进入项目目录
cd "$(dirname "$0")"

# 构建调度器镜像
echo ""
echo "[1/3] 构建 FlexShare Scheduler 镜像..."
if [ -n "$REGISTRY" ]; then
    docker build -t ${REGISTRY}/flexshare-scheduler:${TAG} -f Dockerfile .
    docker push ${REGISTRY}/flexshare-scheduler:${TAG}
else
    docker build -t flexshare-scheduler:${TAG} -f Dockerfile .
fi

# 构建 MPS Service 镜像
echo ""
echo "[2/3] 构建 MPS Info Service 镜像..."
if [ -n "$REGISTRY" ]; then
    docker build -t ${REGISTRY}/flexshare-mps-service:${TAG} -f Dockerfile.mps-service .
    docker push ${REGISTRY}/flexshare-mps-service:${TAG}
else
    docker build -t flexshare-mps-service:${TAG} -f Dockerfile.mps-service .
fi

# 部署到 Kubernetes
echo ""
echo "[3/3] 部署到 Kubernetes..."
if [ -n "$REGISTRY" ]; then
    # 替换镜像地址
    sed -i "s|image: flexshare-scheduler:latest|image: ${REGISTRY}/flexshare-scheduler:${TAG}|g" deploy/kubernetes.yaml
    sed -i "s|image: flexshare-mps-service:latest|image: ${REGISTRY}/flexshare-mps-service:${TAG}|g" deploy/kubernetes.yaml
fi

kubectl apply -f deploy/kubernetes.yaml

echo ""
echo "========================================"
echo "部署完成!"
echo "========================================"
echo ""
echo "查看状态:"
echo "  kubectl get pods -n flexshare-system"
echo ""
echo "查看日志:"
echo "  kubectl logs -n flexshare-system -l app=flexshare-scheduler -f"
