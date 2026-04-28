#!/usr/bin/env python3
"""
GPUColo 推理延迟控制器
实现论文中的两层控制方案:
- 内层: 调整训练任务的sleep interval (每4秒)
- 外层: 调整训练任务的MPS百分比 (每100秒)
"""
import os
import signal
import time
import threading
import numpy as np
import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Callable, List, Tuple
import mmap
import struct

LOG = logging.getLogger(__name__)


@dataclass
class ControllerConfig:
    """控制器配置"""
    inner_period: float = 4.0          # 内层控制周期(秒)
    outer_period: float = 100.0        # 外层控制周期(秒)
    latency_slo: float = 0.085           # 推理延迟SLO(秒)
    min_sleep: float = 0.0             # 最小sleep时间(秒)
    max_sleep: float = 1.0             # 最大sleep时间(秒)
    min_mps: int = 10                  # 最小MPS百分比
    max_mps: int = 100                 # 最大MPS百分比
    mps_threshold: float = 0.02        # MPS调整阈值(2%)
    initial_sleep: float = 0.2         # 初始sleep时间
    initial_mps: int = 80              # 初始MPS百分比
    last_mps_timestamp: int = -1       # 上次读取的MPS时间戳
    local_gpu_id: int = os.environ.get('Local_GPU_ID', '0')               # 本地GPU ID
    inference_idle_threshold: float = 5.0  # 推理空闲阈值(秒),超过该时间无请求则认为无推理任务


@dataclass
class SystemModel:
    """系统模型参数: l(k) = m * s(k) + n"""
    m: float = -0.05   # 斜率(负值,sleep越大latency越小)
    n: float = 0.08    # 截距

    def predict(self, sleep_interval: float) -> float:
        """预测推理延迟"""
        return self.m * sleep_interval + self.n


class SystemIdentifier:
    """在线系统辨识器"""
    
    def __init__(self, window_size: int = 25):
        self.window_size = window_size
        self.data_points: deque = deque(maxlen=window_size)
    
    def add_sample(self, sleep_interval: float, latency: float):
        """添加采样点 (sleep, latency)"""
        # 筛掉 sleep=0 的点,避免影响系统辨识
        if sleep_interval > 1e-6:
            self.data_points.append((sleep_interval, latency))
    
    def fit(self) -> Optional[SystemModel]:
        """线性拟合获取m和n"""
        if len(self.data_points) < 3:
            return None
        
        points = list(self.data_points)
        x = np.array([p[0] for p in points])
        y = np.array([p[1] for p in points])
        
        # 线性回归: y = mx + n
        n = len(x)
        sum_x = np.sum(x)
        sum_y = np.sum(y)
        sum_xy = np.sum(x * y)
        sum_x2 = np.sum(x ** 2)
        
        denominator = n * sum_x2 - sum_x ** 2
        if abs(denominator) < 1e-10:
            return None
        
        m = (n * sum_xy - sum_x * sum_y) / denominator
        intercept = (sum_y - m * sum_x) / n
        
        return SystemModel(m=m, n=intercept)
    
    def clear(self):
        """清空数据点"""
        self.data_points.clear()


class GPUColoController:
    """GPUColo 两层控制器"""
    
    def __init__(self, config: ControllerConfig = None):
        self.config = config or ControllerConfig()
        # 本地GPU ID
        self.local_gpu_id = self.config.local_gpu_id

        # 控制变量
        self.current_sleep: float = self.config.initial_sleep
        self.current_mps: int = self.config.initial_mps
        # 系统模型和辨识器
        self.model = SystemModel()
        self.identifier = SystemIdentifier()
        
        # 推理任务跟踪
        self.last_inference_time: float = 0.0  # 最后一次推理请求的时间戳
        
        # 内层延迟采样(每个小周期清空)
        self.inner_latency_samples: List[float] = []
        # 外层延迟采样(使用队列,时间窗口为100秒)
        # 每个元素为 (timestamp, latency)
        self.outer_latency_queue: deque = deque()
        self.total_inference_time: float = 0.0  # 实时维护的总推理时间
        self._latency_lock = threading.Lock()
        
        # 控制线程
        self._running = False
        self._inner_thread: Optional[threading.Thread] = None
        self._outer_thread: Optional[threading.Thread] = None
        
        # 统计
        self.inner_loop_count = 0
        self.outer_loop_count = 0
    
    def record_latency(self, latency: float):
        """记录一次推理延迟(供外部调用)"""
        current_time = time.time()
        with self._latency_lock:
            self.last_inference_time = current_time  # 更新最后推理时间
            self.inner_latency_samples.append(latency)
            # 插入到外层队列最前面
            self.outer_latency_queue.appendleft((current_time, latency))
            self.total_inference_time += latency
            # 清理超过100秒的旧数据
            self._cleanup_old_latencies(current_time)
    
    def get_inner_avg_latency(self) -> Optional[float]:
        """获取并清空内层周期的平均延迟"""
        with self._latency_lock:
            if not self.inner_latency_samples:
                return None
            avg = np.mean(self.inner_latency_samples)
            self.inner_latency_samples.clear()
            return avg
    
    def _cleanup_old_latencies(self, current_time: float):
        """清理超过100秒的旧延迟数据(需持有锁)"""
        threshold_time = current_time - self.config.outer_period
        # 从队列尾部删除过期数据
        while self.outer_latency_queue and self.outer_latency_queue[-1][0] < threshold_time:
            _, old_latency = self.outer_latency_queue.pop()
            self.total_inference_time -= old_latency
    
    def get_outer_avg_latency(self) -> Optional[float]:
        """获取外层周期(最近100秒)的平均延迟"""
        current_time = time.time()
        with self._latency_lock:
            self._cleanup_old_latencies(current_time)
            if not self.outer_latency_queue:
                return None
            latencies = [lat for _, lat in self.outer_latency_queue]
            return np.mean(latencies)

    def get_outer_total_latency(self) -> Optional[float]:
        """获取外层周期(最近100秒)的总延迟"""
        current_time = time.time()
        with self._latency_lock:
            self._cleanup_old_latencies(current_time)
            if not self.outer_latency_queue:
                return None
            return self.total_inference_time
    
    def get_total_inference_time(self) -> float:
        """获取最近100秒的总推理时间(供外部调用)"""
        current_time = time.time()
        with self._latency_lock:
            self._cleanup_old_latencies(current_time)
            return self.total_inference_time

    def get_recommended_mps(self) -> int:
        """获取推荐的MPS值(供外部调用)"""
        return self.current_mps
    
    def has_active_inference(self) -> bool:
        """判断是否有活跃的推理任务(最近5秒内有推理请求)"""
        if self.last_inference_time == 0.0:
            return False  # 从未有过推理请求
        elapsed = time.time() - self.last_inference_time
        return elapsed < self.config.inference_idle_threshold
    
    def _send_sleep_to_training(self):
        """通过共享内存发送sleep值到训练容器"""
        try:
            # 打开共享内存文件
            with open('/tmp/gpucolo_shm/control_{}.dat'.format(self.local_gpu_id), 'r+b') as f:
                if os.path.getsize('/tmp/gpucolo_shm/control_{}.dat'.format(self.local_gpu_id)) < 12:
                    f.truncate(12)
                mm = mmap.mmap(f.fileno(), 12)  # 12字节: 8字节sleep + 4字节timestamp
                # 写入: [sleep(double),timestamp(int)]
                mm.seek(0)
                mm.write(struct.pack('di', self.current_sleep, int(time.time())))
                mm.close()
        except Exception as e:
            LOG.debug(f"[警告] 发送sleep到训练容器失败: {e}")
            raise e

    def _inner_loop_step(self):
        """内层控制循环单步"""
        # 检查是否有活跃的推理任务
        if not self.has_active_inference():
            # 没有推理任务,将sleep收敛到0
            self.current_sleep = 0.0
            self._send_sleep_to_training()
            self.inner_loop_count += 1
            LOG.debug(f"[内层{self.inner_loop_count}] 无活跃推理任务,sleep=0ms")
            return
        
        avg_latency = self.get_inner_avg_latency()
        if avg_latency == None:
            return
        
        # 记录用于系统辨识
        self.identifier.add_sample(self.current_sleep, avg_latency)
        
        # 计算控制误差
        error = avg_latency - self.config.latency_slo
        
        # 比例控制器: u(k) = (1/m) * (Lref - l(k))
        if abs(self.model.m) > 1e-10:
            delta_sleep = -error / self.model.m
        else:
            delta_sleep = -error * 10  # 默认增益
        
        # 更新sleep时间
        new_sleep = self.current_sleep + delta_sleep
        self.current_sleep = float(np.clip(new_sleep, self.config.min_sleep, self.config.max_sleep))
        # 将这个sleep时间发送到训练端执行
        self._send_sleep_to_training()
        self.inner_loop_count += 1
        LOG.debug(f"[内层{self.inner_loop_count}] latency={avg_latency*1000:.2f}ms, "
                  f"SLO={self.config.latency_slo*1000:.2f}ms, "
                  f"sleep={self.current_sleep*1000:.2f}ms")
    
    def _outer_loop_step(self):
        """外层控制循环单步"""
        # 检查是否有活跃的推理任务
        if not self.has_active_inference():
            # 没有推理任务,将MPS收敛到100
            self.current_mps = 100
            self.outer_loop_count += 1
            LOG.debug(f"[外层{self.outer_loop_count}] 无活跃推理任务,推荐MPS=100%")
            return
        
        # 系统辨识更新模型
        new_model = self.identifier.fit()
        if new_model:
            # 添加模型合理性检查:斜率必须为负
            if new_model.m < 0:
                self.model = new_model
                LOG.debug(f"[外层] 系统辨识更新: m={self.model.m:.4f}, n={self.model.n:.4f}")
            else:
                LOG.debug(f"[外层] 系统辨识结果不合理(m={new_model.m:.4f}>0),保持旧模型")
        # 清空辨识数据，开始新周期
        self.identifier.clear()
        
        # 获取当前延迟
        avg_latency = self.get_outer_avg_latency()
        total_latency = self.get_outer_total_latency()
        if avg_latency is None or total_latency is None:
            self.outer_loop_count += 1
            return
        
        # 计算误差比例
        error_ratio = (avg_latency - self.config.latency_slo) / self.config.latency_slo
        LOG.debug(f"[gpu:{self.local_gpu_id}][外层] latency={avg_latency*1000:.2f}ms, SLO={self.config.latency_slo*1000:.2f}ms, "
                  f"error_ratio={error_ratio*100:.2f}%, total_latency={total_latency:.4f}s")
        # 只有误差超过阈值才调整MPS
        if abs(error_ratio) > self.config.mps_threshold:
            # 如果延迟过高,降低训练MPS; 如果延迟过低,提高训练MPS
            mps_delta = int(-error_ratio * 250)  # 经验增益
            new_mps = self.current_mps + mps_delta
            new_mps = int(np.clip(new_mps, self.config.min_mps, self.config.max_mps))
            # 如果达到100则直接设置,如果降低则直接设置,如果增大需要变化超过10%才调整
            LOG.debug(f"[gpu:{self.local_gpu_id}][外层] 推荐MPS调整: 当前MPS={self.current_mps}%, 计算MPS={new_mps}%, delta={mps_delta}%")
            if mps_delta <0  or new_mps==100 or mps_delta>=10 :
                self.current_mps = new_mps

        self.outer_loop_count += 1
        LOG.debug(f"[gpu:{self.local_gpu_id}][外层{self.outer_loop_count}] 推荐MPS={self.current_mps}%")

    def _inner_loop_runner(self):
        """内层控制线程"""
        while self._running:
            time.sleep(self.config.inner_period)
            if self._running:
                self._inner_loop_step()
    
    def _outer_loop_runner(self):
        """外层控制线程"""
        while self._running:
            time.sleep(self.config.outer_period)
            if self._running:
                self._outer_loop_step()
    
    def start(self):
        """启动控制器"""
        if self._running:
            return
        
        self._running = True
        self._inner_thread = threading.Thread(target=self._inner_loop_runner, daemon=True)
        self._outer_thread = threading.Thread(target=self._outer_loop_runner, daemon=True)
        self._inner_thread.start()
        self._outer_thread.start()
        LOG.debug(f"[GPUColo] 控制器启动 (内层周期={self.config.inner_period}s, 外层周期={self.config.outer_period}s)")
    
    def stop(self):
        """停止控制器"""
        self._running = False
        # 写入一次sleep=0，通知训练端停止sleep
        self.current_sleep = 0.0
        self._send_sleep_to_training()
        if self._inner_thread:
            self._inner_thread.join(timeout=2)
        if self._outer_thread:
            self._outer_thread.join(timeout=2)
        LOG.debug("[GPUColo] 控制器已停止")


# 全局控制器实例
_controller: Optional[GPUColoController] = None


def get_controller() -> GPUColoController:
    """获取全局控制器实例"""
    global _controller
    if _controller is None:
        _controller = GPUColoController()
    return _controller


def init_controller(config: ControllerConfig = None) -> GPUColoController:
    """初始化全局控制器"""
    global _controller
    _controller = GPUColoController(config)
    return _controller
