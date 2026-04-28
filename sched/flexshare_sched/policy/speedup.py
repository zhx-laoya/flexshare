# Copyright 2024 FlexShare Authors. All Rights Reserved.
#
# Speedup 函数模块
# 从 Pollux 移植，用于计算训练任务在不同 GPU 数量下的加速比

import numpy as np
import logging
LOG = logging.getLogger(__name__)
LOG.setLevel(logging.DEBUG)

class SpeedupFunction:
    """
    训练任务的加速函数
    基于 goodput 函数计算不同副本数下的加速比
    
    FlexShare 扩展：支持 MPS 和推理时间参数
    
    注意：由于 mps 和 inf_time 每次调用可能不同，禁用了原有的缓存机制
    """

    def __init__(self, goodput_fn, max_batch_size=None, atomic_bsz_range=None,
                 accumulation=False):
        self._goodput_fn = goodput_fn
        self._max_batch_size = max_batch_size
        self._atomic_bsz_range = atomic_bsz_range
        self._accumulation = accumulation
        
        # 计算基准 goodput（单副本，mps=100，无推理）
        self._base_goodput, _, _ = goodput_fn.optimize(
            num_nodes=1, num_replicas=1, max_batch_size=max_batch_size,
            atomic_bsz_range=atomic_bsz_range, accumulation=accumulation,
            mps=100, inf_time=0.0)

    def __call__(self, num_nodes, num_replicas, mps=100, inf_time=0.0):
        """
        计算加速比
        
        Args:
            num_nodes: 节点数
            num_replicas: 副本数（GPU 数）
            mps: 分配的 GPU 中最小的 MPS 值（0-100），默认 100
            inf_time: 最小 MPS GPU 上的累计推理时间（秒），默认 0
        
        Returns:
            加速比
        """
        assert np.all(np.less_equal(0, num_nodes))
        assert np.all(np.less_equal(num_nodes, num_replicas))
        assert np.all((num_nodes > 0) == (num_replicas > 0))
        
        output_scalar = np.isscalar(num_nodes) and np.isscalar(num_replicas)
        output_shape = np.broadcast(num_nodes, num_replicas).shape
        num_nodes = np.broadcast_to(num_nodes, output_shape).flatten()
        num_replicas = np.broadcast_to(num_replicas, output_shape).flatten()
        
        # 去重计算
        (num_nodes_u, num_replicas_u), inverse = np.unique(
            np.stack([num_nodes, num_replicas]),
            axis=1, return_inverse=True)
        
        # 计算 goodput
        goodput, _, _ = self._goodput_fn.optimize(
            num_nodes_u, num_replicas_u,
            max_batch_size=self._max_batch_size,
            atomic_bsz_range=self._atomic_bsz_range,
            accumulation=self._accumulation,
            mps=mps, inf_time=inf_time)
        
        # 计算 speedup
        speedup = goodput[inverse] / self._base_goodput
        LOG.debug(f">>>>>> SpeedupFunction: num_nodes={num_nodes}, num_replicas={num_replicas}, "
                  f"mps={mps}, inf_time={inf_time}, speedup={speedup}")
        assert np.all(np.less_equal(0, speedup))
        speedup = speedup.reshape(output_shape)
        return speedup.item() if output_scalar else speedup


class SimpleSpeedupFunction:
    """
    简单的加速函数（用于没有 hints 的任务）
    假设线性加速
    
    FlexShare 扩展：支持 MPS 参数（简单处理）
    """
    
    def __init__(self, efficiency=0.9):
        """
        Args:
            efficiency: 并行效率（0-1）
        """
        self.efficiency = efficiency
    
    def __call__(self, num_nodes, num_replicas, mps=100, inf_time=0.0):
        """
        计算加速比
        简单模型：speedup = num_replicas * efficiency * (mps / 100)
        
        Args:
            num_nodes: 节点数
            num_replicas: 副本数（GPU 数）
            mps: 最小 MPS 值（0-100），默认 100
            inf_time: 推理时间（秒），默认 0（简单模型忽略此参数）
        """
        # MPS 系数：mps=100 时为 1，mps=50 时为 0.5
        mps_factor = max(mps, 1) / 100.0
        
        if np.isscalar(num_replicas):
            if num_replicas == 0:
                return 0.0
            return num_replicas * self.efficiency * mps_factor
        
        result = np.array(num_replicas, dtype=float) * self.efficiency * mps_factor
        result[num_replicas == 0] = 0.0
        return result

