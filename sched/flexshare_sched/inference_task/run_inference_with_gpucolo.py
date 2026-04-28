#!/usr/bin/env python3
"""
集成GPUColo控制器的推理任务运行器
将推理任务和GPUColo控制器整合为一个容器
"""
import torch
import torchvision.models as models
import time
import argparse
import os
import json
import numpy as np
from datetime import datetime
from typing import Optional

from gpucolo_controller import (
    GPUColoController, 
    ControllerConfig, 
    init_controller,
    get_controller
)


class InferenceWithGPUColo:
    """集成GPUColo控制的推理容器"""
    
    def __init__(
        self,
        gpu_id: int = 0,
        batch_size: int = 64,
        batch_num: int = 200,
        model_name: str = "resnet50",
        max_sleep_time: float = 1.0,
        latency_slo: float = 0.085
    ):
        self.gpu_id = gpu_id
        self.batch_size = batch_size
        self.batch_num = batch_num
        self.model_name = model_name
        self.max_sleep_time = max_sleep_time
        
        # 初始化GPUColo控制器
        config = ControllerConfig(
            latency_slo=latency_slo,
            inner_period=4.0,
            outer_period=100.0
        )
        self.controller = init_controller(config)
        
        # 模型和设备
        self.device = None
        self.model = None
    
    def _setup_device(self):
        """设置GPU设备"""
        if torch.cuda.is_available():
            self.device = torch.device(f"cuda:{self.gpu_id}")
            torch.cuda.set_device(self.gpu_id)
            print(f"Using GPU {self.gpu_id}: {torch.cuda.get_device_name(self.gpu_id)}")
        else:
            self.device = torch.device("cpu")
            print("CUDA not available, using CPU")
    
    def _load_model(self):
        """加载模型"""
        print(f"Loading {self.model_name} model...")
        if self.model_name == "resnet50":
            self.model = models.resnet50(pretrained=False)
        elif self.model_name == "resnet101":
            self.model = models.resnet101(pretrained=False)
        elif self.model_name == "resnet152":
            self.model = models.resnet152(pretrained=False)
        else:
            raise ValueError(f"Unsupported model: {self.model_name}")
        
        self.model = self.model.to(self.device)
        self.model.eval()
    
    def run(self) -> dict:
        """运行推理任务"""
        start_time = time.time()
        
        # 设置设备和模型
        self._setup_device()
        self._load_model()
        
        # 启动GPUColo控制器
        self.controller.start()
        
        mps_percentage = int(os.environ.get('CUDA_MPS_ACTIVE_THREAD_PERCENTAGE', '100'))
        print(f"\n{'='*60}")
        print(f"当前MPS设置: {mps_percentage}%")
        print(f"Running inference for {self.batch_num} batches")
        print(f"  Batch size: {self.batch_size}")
        print(f"  Latency SLO: {self.controller.config.latency_slo*1000:.2f}ms")
        print(f"{'='*60}\n")
        
        batch_times = []
        intervals = []
        total_images = 0
        
        with torch.no_grad():
            for i in range(self.batch_num):
                current_batch_size = self.batch_size
                input_tensor = torch.randn(current_batch_size, 3, 224, 224, device=self.device)
                
                # 记录batch推理时间
                batch_start = time.time()
                output = self.model(input_tensor)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                batch_end = time.time()
                
                batch_latency = batch_end - batch_start
                batch_times.append(batch_latency)
                total_images += current_batch_size
                
                # 向控制器报告延迟
                self.controller.record_latency(batch_latency)
                
                # 释放显存
                del output, input_tensor
                
                if (i + 1) % 10 == 0:
                    recent_avg = np.mean(batch_times[-10:])
                    print(f"  Batch {i+1}/{self.batch_num}, 最近10批平均: {recent_avg*1000:.2f}ms")
                
                # 模拟请求间隔
                if i < self.batch_num - 1:
                    interval = np.random.exponential(self.max_sleep_time)
                    intervals.append(interval)
                    time.sleep(interval)
        
        # 停止控制器
        self.controller.stop()
        
        end_time = time.time()
        total_time = end_time - start_time
        
        # 统计结果
        results = {
            "model": self.model_name,
            "gpu_id": self.gpu_id,
            "batch_size": self.batch_size,
            "batch_num": self.batch_num,
            "total_images": total_images,
            "total_time_s": round(total_time, 3),
            "avg_batch_time_ms": round(np.mean(batch_times) * 1000, 2),
            "throughput_imgs_per_sec": round(total_images / total_time, 2),
            "latency_slo_ms": self.controller.config.latency_slo * 1000,
            "inner_loops": self.controller.inner_loop_count,
            "outer_loops": self.controller.outer_loop_count,
            "timestamp": datetime.now().isoformat()
        }
        
        self._print_results(results)
        self._save_results(results)
        
        return results
    
    def _print_results(self, results: dict):
        """打印结果"""
        print("\n" + "="*60)
        print("Inference Results:")
        print("="*60)
        print(f"Model:              {results['model']}")
        print(f"Total Time:         {results['total_time_s']:.3f} s")
        print(f"Avg Batch Time:     {results['avg_batch_time_ms']:.2f} ms")
        print(f"Latency SLO:        {results['latency_slo_ms']:.2f} ms")
        print(f"Throughput:         {results['throughput_imgs_per_sec']:.2f} images/s")
        print(f"Inner Loops:        {results['inner_loops']}")
        print(f"Outer Loops:        {results['outer_loops']}")
        print("="*60)
    
    def _save_results(self, results: dict):
        """保存结果"""
        log_dir = os.path.join(os.path.dirname(__file__), "..", "logs", "inference")
        os.makedirs(log_dir, exist_ok=True)
        log_file = os.path.join(log_dir, f"gpucolo_inference_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
        
        with open(log_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {log_file}")


def main():
    parser = argparse.ArgumentParser(description='Run inference with GPUColo controller')
    parser.add_argument('--gpu', type=int, default=0, help='GPU device ID')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    parser.add_argument('--batch_num', type=int, default=200, help='Number of batches')
    parser.add_argument('--model', type=str, default='resnet50',
                        choices=['resnet50', 'resnet101', 'resnet152'])
    parser.add_argument('--max_sleep_time', type=float, default=0.1,
                        help='Mean request interval (exponential distribution)')
    parser.add_argument('--latency_slo', type=float, default=0.1,
                        help='Latency SLO in seconds (default: 0.1s = 100ms)')
    args = parser.parse_args()
    
    container = InferenceWithGPUColo(
        gpu_id=args.gpu,
        batch_size=args.batch_size,
        batch_num=args.batch_num,
        model_name=args.model,
        max_sleep_time=args.max_sleep_time,
        latency_slo=args.latency_slo
    )
    
    try:
        container.run()
    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == "__main__":
    exit(main())
