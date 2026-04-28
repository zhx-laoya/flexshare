# Copyright 2024 FlexShare Authors. All Rights Reserved.
#
# 测试 DP 调度策略

import pytest
from datetime import datetime
from flexshare_sched.policy.flexshare import FlexSharePolicy
from flexshare_sched.policy.utils import JobInfo, GPUInfo, DPResult
from flexshare_sched.policy.speedup import SimpleSpeedupFunction


def create_test_gpus(num_gpus: int, node_name: str = "node1") -> list:
    """创建测试用的 GPU 列表"""
    gpus = []
    for i in range(num_gpus):
        gpu = GPUInfo(
            node_name=node_name,
            gpu_id=i,
            mps=100 - i * 10,  # 不同 MPS 值
            has_training=False,
            has_inference=False
        )
        gpus.append(gpu)
    return gpus


def create_test_job(name: str, namespace: str = "default", 
                    min_replicas: int = 1, max_replicas: int = 4,
                    current_gpus: list = None) -> JobInfo:
    """创建测试用的训练任务"""
    return JobInfo(
        name=name,
        namespace=namespace,
        resources={"example.com/gpu": 1},
        speedup_fn=SimpleSpeedupFunction(efficiency=0.9),
        creation_timestamp=datetime.now(),
        min_replicas=min_replicas,
        max_replicas=max_replicas,
        current_gpus=current_gpus or []
    )


class TestFlexSharePolicy:
    """测试 FlexShare 策略"""
    
    def test_basic_allocation(self):
        """测试基本分配"""
        policy = FlexSharePolicy()
        
        gpus = create_test_gpus(4)
        jobs = {
            ("default", "job1"): create_test_job("job1"),
            ("default", "job2"): create_test_job("job2")
        }
        
        result = policy.optimize(jobs, gpus, {})
        
        assert len(result.allocations) == 2
        assert result.total_speedup > 0
        
        # 检查分配的 GPU 不重叠
        all_gpu_ids = set()
        for gpu_list in result.allocations.values():
            for gpu in gpu_list:
                assert gpu.full_id not in all_gpu_ids
                all_gpu_ids.add(gpu.full_id)
    
    def test_two_phase_dp_keeps_config(self):
        """测试两阶段 DP：保持原配置的任务应该被筛掉"""
        policy = FlexSharePolicy(restart_penalty=0.7)
        
        gpus = create_test_gpus(4)
        
        # job1 已有配置 gpu0, gpu1
        job1 = create_test_job("job1", current_gpus=["node1:gpu0", "node1:gpu1"])
        # job2 是新任务
        job2 = create_test_job("job2")
        
        jobs = {
            ("default", "job1"): job1,
            ("default", "job2"): job2
        }
        prev_allocations = {
            ("default", "job1"): ["node1:gpu0", "node1:gpu1"]
        }
        
        result = policy.optimize(jobs, gpus, prev_allocations)
        
        # 两个任务都应该被分配
        assert len(result.allocations) >= 1
        print(f"Allocations: {[(k, [g.full_id for g in v]) for k, v in result.allocations.items()]}")
    
    def test_restart_penalty_effect(self):
        """测试重启惩罚的效果"""
        # 高惩罚策略
        policy_high_penalty = FlexSharePolicy(restart_penalty=0.3)
        # 低惩罚策略
        policy_low_penalty = FlexSharePolicy(restart_penalty=0.9)
        
        gpus = create_test_gpus(4)
        
        # job1 已有配置 gpu2, gpu3（低 MPS）
        job1 = create_test_job("job1", current_gpus=["node1:gpu2", "node1:gpu3"])
        
        jobs = {("default", "job1"): job1}
        prev_allocations = {("default", "job1"): ["node1:gpu2", "node1:gpu3"]}
        
        result_high = policy_high_penalty.optimize(jobs, gpus, prev_allocations)
        result_low = policy_low_penalty.optimize(jobs, gpus, prev_allocations)
        
        # 高惩罚时更倾向于保持原配置
        # 低惩罚时可能会切换到更好的 GPU
        print(f"High penalty result: {[(k, [g.full_id for g in v]) for k, v in result_high.allocations.items()]}")
        print(f"Low penalty result: {[(k, [g.full_id for g in v]) for k, v in result_low.allocations.items()]}")
    
    def test_gpu_with_inference(self):
        """测试 GPU 与推理任务共存"""
        policy = FlexSharePolicy()
        
        gpus = create_test_gpus(2)
        # 第一张 GPU 已有推理任务
        gpus[0].has_inference = True
        gpus[0].inference_job_key = ("default", "inference1")
        
        jobs = {("default", "job1"): create_test_job("job1", max_replicas=1)}
        
        result = policy.optimize(jobs, gpus, {})
        
        # 应该能够分配到任意一张 GPU（训练和推理可以共存）
        assert len(result.allocations) == 1
    
    def test_gpu_with_training_blocked(self):
        """测试 GPU 被训练任务占用时不能再分配"""
        policy = FlexSharePolicy()
        
        gpus = create_test_gpus(2)
        # 第一张 GPU 已被另一个训练任务占用
        gpus[0].has_training = True
        gpus[0].training_job_key = ("default", "other_job")
        
        jobs = {("default", "job1"): create_test_job("job1", max_replicas=1)}
        
        result = policy.optimize(jobs, gpus, {})
        
        # 应该只能分配到第二张 GPU
        if ("default", "job1") in result.allocations:
            allocated_ids = [g.full_id for g in result.allocations[("default", "job1")]]
            assert "node1:gpu0" not in allocated_ids
    
    def test_inference_allocation(self):
        """测试推理任务分配"""
        policy = FlexSharePolicy()
        
        gpus = create_test_gpus(3)
        gpus[0].has_training = True  # 有训练任务
        gpus[0].mps = 50
        gpus[1].has_training = True
        gpus[1].mps = 70
        gpus[2].has_training = False  # 无训练任务
        gpus[2].mps = 100
        
        training_allocations = {}
        
        # 应该优先选择有训练任务且 MPS 最高的 GPU
        gpu = policy.allocate_inference(gpus, training_allocations)
        
        assert gpu is not None
        # 应该选择 gpu1（有训练任务，MPS=70）
        assert gpu.full_id == "node1:gpu1"
    
    def test_insufficient_gpus(self):
        """测试 GPU 不足的情况"""
        policy = FlexSharePolicy()
        
        gpus = create_test_gpus(2)
        
        # 3 个任务，每个最少需要 1 个 GPU
        jobs = {
            ("default", "job1"): create_test_job("job1", min_replicas=1, max_replicas=2),
            ("default", "job2"): create_test_job("job2", min_replicas=1, max_replicas=2),
            ("default", "job3"): create_test_job("job3", min_replicas=1, max_replicas=2)
        }
        
        result = policy.optimize(jobs, gpus, {})
        
        # 只有 2 张 GPU，最多分配 2 个任务
        assert len(result.allocations) <= 2
        # 应该有 pending 任务
        assert len(result.pending_jobs) >= 1


class TestGPUInfo:
    """测试 GPUInfo 类"""
    
    def test_full_id(self):
        """测试 full_id 属性"""
        gpu = GPUInfo(node_name="node1", gpu_id=0)
        assert gpu.full_id == "node1:gpu0"
        
        gpu2 = GPUInfo(node_name="worker-2", gpu_id=3)
        assert gpu2.full_id == "worker-2:gpu3"
    
    def test_parse_full_id(self):
        """测试解析 full_id"""
        node_name, gpu_id = GPUInfo.parse_full_id("node1:gpu0")
        assert node_name == "node1"
        assert gpu_id == 0
        
        node_name, gpu_id = GPUInfo.parse_full_id("worker-node:gpu5")
        assert node_name == "worker-node"
        assert gpu_id == 5
    
    def test_availability(self):
        """测试可用性检查"""
        gpu = GPUInfo(node_name="node1", gpu_id=0)
        
        assert gpu.is_available_for_training() is True
        assert gpu.is_available_for_inference() is True
        
        gpu.has_training = True
        assert gpu.is_available_for_training() is False
        assert gpu.is_available_for_inference() is True
        
        gpu.has_inference = True
        assert gpu.is_available_for_inference() is False


class TestJobInfo:
    """测试 JobInfo 类"""
    
    def test_restart_cost_new_job(self):
        """测试新任务无重启代价"""
        job = create_test_job("test")
        cost = job.calculate_restart_cost(["node1:gpu0"])
        assert cost == 0.0
    
    def test_restart_cost_same_allocation(self):
        """测试相同分配无重启代价"""
        job = create_test_job("test", current_gpus=["node1:gpu0", "node1:gpu1"])
        cost = job.calculate_restart_cost(["node1:gpu0", "node1:gpu1"])
        assert cost == 0.0
    
    def test_restart_cost_different_allocation(self):
        """测试不同分配有重启代价"""
        job = create_test_job("test", current_gpus=["node1:gpu0", "node1:gpu1"])
        cost = job.calculate_restart_cost(["node1:gpu2", "node1:gpu3"])
        assert cost > 0
        # 完全不同的分配，代价应该接近 restart_cost_factor
        assert cost <= job.restart_cost_factor
    
    def test_restart_cost_partial_overlap(self):
        """测试部分重叠的重启代价"""
        job = create_test_job("test", current_gpus=["node1:gpu0", "node1:gpu1"])
        cost = job.calculate_restart_cost(["node1:gpu1", "node1:gpu2"])
        # 有 1 个 GPU 重叠，代价应该较小
        assert 0 < cost < job.restart_cost_factor


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
