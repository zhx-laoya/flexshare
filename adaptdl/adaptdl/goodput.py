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


import autograd
import numpy as np
import collections
import scipy.optimize
import scipy.stats


# Parameters for a performance model which predicts the per-step time of
# distributed SGD using all-reduce. At a high level, models compute time and
# network time separately, and combines them with some degree of overlap.
# Compute time is modeled as a linear function of the local batch size.
# Network time is modeled using different parameters depending on if the job
# is inter-node (there exists a pair of replicas on different nodes), or
# intra-node (all replicas are on the same node). For both cases, network time
# is modeled as a constant term plus a retrogression term which increases
# linearly with the total number of replicas.
#
# FlexShare 扩展：支持 MPS 和推理时间参数
# T_compute = k1*(bs/mps) + k2*bs + k3*(1/mps) + k4*inf_time + k5
# 其中 k2 = beta_c, k5 = alpha_c
PerfParams = collections.namedtuple("PerfParams", [
    # 原有参数（含义在 FlexShare 模式下有扩展）
    # T_compute ~ alpha_c + beta_c * local_bsz (原始模式)
    # T_compute = k1*(bs/mps) + beta_c*bs + k3*(1/mps) + k4*inf_time + alpha_c (FlexShare 模式)
    "alpha_c",  # Constant term of compute time (即 k5)
    "beta_c",   # Multiplicative factor of compute time (即 k2)
    # If inter-node: T_network ~ alpha_n + beta_n * replicas
    "alpha_n",  # Constant term of inter-node network time
    "beta_n",   # Retrogression factor of inter-node network time
    # If intra-node: T_network ~ alpha_r + beta_r * replicas
    "alpha_r",  # Constant term of intra-node network time
    "beta_r",   # Retrogression factor of intra-node network time
    # T_step ~ (T_compute ^ gamma + T_network ^ gamma) ^ (1 / gamma)
    # Essentially is a p-norm where p = gamma. When p ~ 1 then
    # T_step ~ T_compute + T_network, indicating no overlap between compute
    # and network. When p -> infinity then T_step = max(T_compute, T_network),
    # indicating perfect overlap. We limit gamma to [1, 10] since 10 is close
    # enough to approximate the max function for our purposes.
    "gamma",    # Models the degree of overlap between compute and network
    # FlexShare 新增参数：MPS 相关系数
    "k1",       # bs/mps 交互项系数
    "k3",       # 1/mps 项系数
    "k4",       # inf_time 项系数
])

GradParams = collections.namedtuple("GradParams", ["sqr", "var"])


class GoodputFunction(object):

    def __init__(self, perf_params, grad_params, init_batch_size):
        self._perf_params = PerfParams(*perf_params)
        self._grad_params = GradParams(*grad_params)
        self._init_batch_size = init_batch_size

    def __call__(self, num_nodes, num_replicas, atomic_bsz, accum_steps,
                 mps=100, inf_time=0.0):
        """
        计算 Goodput
        
        Args:
            num_nodes: 节点数
            num_replicas: 副本数
            atomic_bsz: 单 GPU batch size
            accum_steps: 梯度累积步数
            mps: 最小 MPS 值（0-100），默认 100 表示无推理共置
            inf_time: 累计推理时间（秒），默认 0
        """
        return self.evaluate(num_nodes, num_replicas, atomic_bsz, accum_steps,
                            mps, inf_time)

    def evaluate(self, num_nodes, num_replicas, atomic_bsz, accum_steps,
                 mps=100, inf_time=0.0):
        batch_size = num_replicas * atomic_bsz * (accum_steps + 1)
        assert np.all(self._init_batch_size <= batch_size)
        return self.throughput(num_nodes, num_replicas, atomic_bsz,
                               accum_steps, mps, inf_time) * self.efficiency(batch_size)

    def throughput(self, num_nodes, num_replicas, atomic_bsz, accum_steps,
                   mps=100, inf_time=0.0):
        accum_time = _predict_accum_time(self._perf_params, atomic_bsz,
                                         mps, inf_time)
        network_time = _predict_network_time(self._perf_params,
                                             num_nodes, num_replicas)
        optim_time = np.exp(_predict_log_optim_time(self._perf_params,
                                                    accum_time, network_time))
        total_time = accum_steps * accum_time + optim_time
        batch_size = num_replicas * atomic_bsz * (accum_steps + 1)
        return batch_size / total_time

    def efficiency(self, batch_size):
        grad_sqr = self._grad_params.sqr
        grad_var = self._grad_params.var
        scale = batch_size / self._init_batch_size
        denom = grad_var / scale + grad_sqr
        gain = np.where(denom > 0, (grad_var + grad_sqr) / denom, 1.0)
        return gain / scale

    def optimize(self, num_nodes, num_replicas, max_batch_size=None,
                 atomic_bsz_range=None, accumulation=False,
                 mps=100, inf_time=0.0):
        """
        优化并返回最佳 goodput 配置
        
        Args:
            num_nodes: 节点数
            num_replicas: 副本数
            max_batch_size: 最大 batch size
            atomic_bsz_range: atomic batch size 范围
            accumulation: 是否使用梯度累积
            mps: 最小 MPS 值（0-100），默认 100
            inf_time: 累计推理时间（秒），默认 0
        """
        assert np.all(np.less_equal(1, num_nodes))
        assert np.all(np.less_equal(num_nodes, num_replicas))
        if max_batch_size is None:
            max_batch_size = self._init_batch_size
        assert self._init_batch_size <= max_batch_size
        atomic_bsz_range = atomic_bsz_range or (None, None)
        min_atomic_bsz = atomic_bsz_range[0] or 1
        max_atomic_bsz = atomic_bsz_range[1] or max_batch_size
        # Remember what the output shape/format should be and flatten inputs.
        output_shape = np.broadcast(num_nodes, num_replicas).shape
        output_scalar = np.isscalar(num_nodes) or np.isscalar(num_replicas)
        num_nodes = np.broadcast_to(num_nodes, output_shape).flatten()
        num_replicas = np.broadcast_to(num_replicas, output_shape).flatten()
        # Samples 50 different total batch sizes in geometric space.
        min_batch_size = np.maximum(self._init_batch_size,
                                    min_atomic_bsz * num_replicas)
        batch_size = np.geomspace(min_batch_size, max_batch_size)
        local_bsz = batch_size / num_replicas
        eps = 1e-8  # Tolerance for floor/ceil operations.
        if accumulation:
            # If local_bsz size exceeds the max atomic batch size, split it
            # into a number of batches to form (atomic_bsz, accum_steps) such
            # that (atomic_bsz * (accum_steps + 1)) is close to local_bsz.
            #
            # If num_replicas == 1 and local_bsz > self._init_batch_size, then
            # set accum_steps to at least 1. This is because the gradient
            # statistics used for scaling up the learning rate are inaccurate
            # when there is only one atomic minibatch to estimate them from.
            accum_steps = np.ceil(local_bsz / max_atomic_bsz - eps) - 1
            accum_steps = np.where(
                np.logical_and(num_replicas == 1,
                               local_bsz > self._init_batch_size + eps),
                np.maximum(accum_steps, 1), accum_steps).astype(int)
        else:
            accum_steps = np.zeros_like(local_bsz, dtype=np.int)
        atomic_bsz = np.ceil(local_bsz / (accum_steps + 1) - eps).astype(int)
        # Evaluate the goodput of all candidate configurations.
        goodput = self.evaluate(num_nodes, num_replicas,
                                atomic_bsz, accum_steps, mps, inf_time)
        # Set the goodput of invalid configurations to 0.0.
        goodput = np.where((min_atomic_bsz <= atomic_bsz) &
                           (atomic_bsz <= max_atomic_bsz), goodput, 0.0)
        # Find the indices of the best configurations.
        indices = np.argmax(goodput, axis=0), np.arange(goodput.shape[1])
        # Restore the correct output shape and return results.
        goodput = goodput[indices].reshape(output_shape)
        atomic_bsz = atomic_bsz[indices].reshape(output_shape)
        accum_steps = accum_steps[indices].reshape(output_shape)
        if output_scalar:
            goodput = goodput.item()
            atomic_bsz = atomic_bsz.item()
            accum_steps = accum_steps.item()
        return goodput, atomic_bsz, accum_steps


def fit_perf_params(num_nodes, num_replicas, atomic_bsz,
                    accum_step_time, optim_step_time,
                    mps=None, inf_time=None):
    """
    拟合性能模型参数
    
    Args:
        num_nodes: 节点数数组
        num_replicas: 副本数数组
        atomic_bsz: batch size 数组
        accum_step_time: 实测累积步时间数组
        optim_step_time: 实测优化步时间数组
        mps: MPS 值数组（可选），若提供则拟合 k1, k3, k4
        inf_time: 推理时间数组（可选）
    
    Returns:
        PerfParams (包含 10 个参数)
    """
    # Fit the performance model given accum time and optim time measurements
    # for different configurations of num_nodes, num_replicas, and atomic_bsz.

    # HACK: We want to use the original numpy module for calls from the
    # SpeedupFunction for performance reasons, but also need those functions to
    # use autograd.numpy when we want to differentiate them. We patch the
    # global np reference only for the code invoked rom this function.
    global np  # Replace numpy from autograd.
    orig_np = np
    np = autograd.numpy

    num_nodes = np.array(num_nodes)
    num_replicas = np.array(num_replicas)
    local_bsz = np.array(atomic_bsz)
    accum_step_time = np.array(accum_step_time)
    optim_step_time = np.array(optim_step_time)
    
    # 处理 MPS 和 inf_time 参数
    if mps is not None and inf_time is not None:
        mps = np.array(mps)
        inf_time = np.array(inf_time)
    else:
        # 默认值：mps=100, inf_time=0
        mps = np.full_like(local_bsz, 100, dtype=float)
        inf_time = np.zeros_like(local_bsz, dtype=float)

    # Set initial params to reasonable values.
    # 参数顺序: alpha_c, beta_c, alpha_n, beta_n, alpha_r, beta_r, gamma, k1, k3, k4
    params = [1e-1, 1e-2, 1e-1, 1e-2, 1e-1, 1e-2, 1.0 + 1e-3, 1e-4, 1e-4, 1e-4]
    # alpha_c (k5) 允许为负数；其余参数保持正数约束
    lower = [-np.inf, 1e-8, 1e-8, 1e-8, 1e-8, 1e-8, 1.0, 1e-8, 1e-8, 1e-8]
    upper = [np.inf, np.inf, np.inf, np.inf, np.inf, np.inf, 10.0, np.inf, np.inf, np.inf]
    
    if len(np.unique(atomic_bsz)) == 1:
        # Fix alpha_c if only observed a single atomic batch size.
        # This makes the speedup model optimistic with respect to
        # scaling up the batchsize. This will assign equal weight
        # to the constant and multplicative factors for accum time
        # if there is only a single datapoint (which is by far the
        # most likely case for this scenario)
        params[0] = upper[0] = lower[0] = np.mean(accum_step_time) / 2
    if not np.any(num_nodes > 1):
        # Fix alpha_n and beta_n if no multi-node observations.
        params[2] = upper[2] = lower[2]
        params[3] = upper[3] = lower[3]
    if not np.any(np.logical_and(num_nodes == 1, num_replicas > 1)):
        # Fix alpha_r and beta_r if no single-node/multi-replica observations.
        params[4] = upper[4] = lower[4]
        params[5] = upper[5] = lower[5]
    if not np.any(num_replicas > 2):
        # Fix beta_n and beta_r if no replicas > 2.
        params[3] = upper[3] = lower[3]
        params[5] = upper[5] = lower[5]
        
    bounds = scipy.optimize.Bounds(lower, upper, keep_feasible=True)
    args = (num_nodes, num_replicas, atomic_bsz,
            accum_step_time, optim_step_time, mps, inf_time)
    # FIXME: need to handle optimization failures and propagate to the Trainer.
    grad_fn = autograd.grad(_obj_fn)
    result = scipy.optimize.minimize(_obj_fn, params, args=args,
                                     jac=grad_fn, bounds=bounds)
    params = result.x
    
    # 添加调试日志：打印拟合输入数据和结果
    import logging
    _LOG = logging.getLogger(__name__)
    _LOG.debug(f"[fit_perf_params] Input data points: {len(num_nodes)}")
    _LOG.debug(f"  num_nodes: {orig_np.unique(num_nodes, return_counts=True)}")
    _LOG.debug(f"  num_replicas: {orig_np.unique(num_replicas, return_counts=True)}")
    _LOG.debug(f"  optim_step_time stats: min={optim_step_time.min():.4f}, "
               f"max={optim_step_time.max():.4f}, mean={optim_step_time.mean():.4f}")
    _LOG.debug(f"  Fitted params: alpha_n={params[2]:.6f}, beta_n={params[3]:.6f}, "
               f"alpha_r={params[4]:.6f}, beta_r={params[5]:.6f}")
    _LOG.debug(f"  Optimizer: success={result.success}, fun={result.fun:.6f}")
    
    if not any(num_nodes > 1):
        # Enforce prior: alpha_n and beta_n are at least alpha_r and beta_r.
        params[2] = max(params[2], params[4] * 1.1)
        params[3] = max(params[3], params[5] * 1.1)
    np = orig_np  # Restore original numpy.
    return PerfParams(*params)


def _rmse(pred, true):
    return np.sqrt(((pred - true) ** 2).mean())


def _obj_fn(params, num_nodes, num_replicas, atomic_bsz,
            accum_step_time, optim_step_time, mps, inf_time):
    """
    目标函数：计算预测误差
    
    Args:
        params: 参数数组 (10 个参数)
        mps: MPS 值数组
        inf_time: 推理时间数组
    """
    params = PerfParams(*params)
    pred_accum = _predict_accum_time(params, atomic_bsz, mps, inf_time)
    pred_network = _predict_network_time(params, num_nodes, num_replicas)
    pred_log_optim = _predict_log_optim_time(params, pred_accum, pred_network)
    # RMSLError of accum step time predictions.
    err1 = _rmse(np.log(pred_accum), np.log(accum_step_time))
    # RMSLError of optim step time predictions.
    err2 = _rmse(pred_log_optim, np.log(optim_step_time))
    # L2 regularization towards a smaller gamma, because it's easier to
    # optimize the alpha and beta parameters when gamma is smaller.
    reg1 = 1e-3 * (params.gamma - 1) ** 2
    # Penalize retrogression terms to prefer a more optimistic model.
    reg2 = 1e-2 * ((params.beta_n / params.alpha_n) ** 2 +
                   (params.beta_r / params.alpha_r) ** 2)
    # 对新增的 k1, k3, k4 参数添加轻微正则化，避免过拟合
    reg3 = 1e-3 * (params.k1 ** 2 + params.k3 ** 2 + params.k4 ** 2)
    # 惩罚过大的 alpha_n，防止网络开销被高估
    # 合理的 alpha_n 一般不超过 0.05s（50ms），超过此值增加惩罚
    reg4 = 1e-1 * np.maximum(params.alpha_n - 0.05, 0) ** 2
    return err1 + err2 + reg1 + reg2 + reg3 + reg4


def _predict_accum_time(params, atomic_bsz, mps=100, inf_time=0.0):
    """
    计算累积步时间（T_compute）
    
    FlexShare 公式: T_compute = k1*(bs/mps) + k2*bs + k3*(1/mps) + k4*inf_time + k5
    其中 k2 = beta_c, k5 = alpha_c
    
   
    
    Args:
        params: PerfParams 参数
        atomic_bsz: 单 GPU batch size
        mps: MPS 值（0-100），默认 100
        inf_time: 累计推理时间（秒），默认 0
    """
    params = PerfParams(*params)
    
    # 防止除零
    mps = np.maximum(mps, 1)
    
    # FlexShare 公式: k1*(bs/mps) + k2*bs + k3*(1/mps) + k4*inf_time + k5
    result = (params.k1 * atomic_bsz / mps +      # bs/mps 交互项
              params.beta_c * atomic_bsz +         # k2 * bs (原有 beta_c)
              params.k3 / mps +                    # 1/mps 项
              params.k4 * inf_time +               # inf_time 项
              params.alpha_c)                      # k5 (原有 alpha_c)
    # alpha_c 可能为负，确保结果为正（后续有 log 运算）
    return np.maximum(result, 1e-8)


def _predict_log_optim_time(params, accum_time, network_time):
    gamma = PerfParams(*params).gamma
    # 确保底数为正，防止 power 运算产生 NaN
    accum_time = np.maximum(accum_time, 1e-8)
    network_time = np.maximum(network_time, 1e-8)
    return np.log(accum_time ** gamma + network_time ** gamma) / gamma


def _predict_network_time(params, num_nodes, num_replicas):
    params = PerfParams(*params)
    # Select the most significant link between replicas, currently either
    # inter-node (nodes > 1) or intra-node (replicas > 1). Note that if
    # replicas == 1 then neither of these two conditions are matched.
    conds = [num_nodes > 1, num_replicas > 1]
    # Bandwidth is bottlenecked by the most significant link, alpha models
    # the overhead of transferring data across that link.
    bottleneck = np.select(conds, [params.alpha_n, params.alpha_r], 1e-8)
    # Assuming ring all-reduce, communication happens in a number of rounds
    # equal to the number of replicas. beta models the performance
    # retrogression from increasing the number of replicas beyond 2.
    retrogress = np.select(conds, [params.beta_n, params.beta_r], 1e-8)
    retrogress = retrogress * np.maximum(num_replicas - 2, 1e-8)
    return (bottleneck + retrogress)

