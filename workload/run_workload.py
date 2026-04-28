#!/usr/bin/env python3
"""
工作负载任务提交和监控脚本
支持训练任务和推理任务
"""

import csv
import subprocess
import time
import shutil
import os
import json
import argparse
from datetime import datetime
import matplotlib.pyplot as plt
import numpy as np
import threading

APP_TO_YAML = {
    'cifar10': '../tests/resnet18.yaml',
    'imagenet': '../tests/resnet50.yaml',
    'deepspeech2': '../tests/deepspeech2.yaml',
    'ncf': '../tests/ncf.yaml',
    'bert': '../tests/bert.yaml',
    'yolov3': '../tests/yolov3.yaml'
}

INFERENCE_YAML = '../inference.yaml'

LS_CMD = 'python3 ../cli/adaptdl_simplified.py ls'
GPU_CSV_SOURCE = '/tmp/csv-storage/flexshare_gpu_utilization.csv'
EXAMPLES_PATH = '/root/flexshare_examples/inference/logs'
CSV_NAME = 'workload.csv'
GPU_CSV_NAME = 'flexshare_gpu_utilization.csv'

def submit_task(application):
    """提交训练任务"""
    yaml_file = APP_TO_YAML.get(application)
    if not yaml_file:
        print(f"未知应用类型: {application}")
        return False
    cmd = f'python3 ../cli/adaptdl_simplified.py submit -f {yaml_file}'
    print(f"提交训练任务: {application}")
    subprocess.run(cmd, shell=True)
    return True


def submit_inference_task():
    """提交推理任务"""
    cmd = f'kubectl create -f {INFERENCE_YAML}'
    print(f"提交推理任务: {INFERENCE_YAML}")
    subprocess.run(cmd, shell=True)
    return True


def get_task_status():
    """获取训练任务状态"""
    try:
        result = subprocess.run(LS_CMD, shell=True, capture_output=True, text=True)
        lines = result.stdout.strip().split('\n')
        
        succeeded = 0
        total = 0
        runtimes = []
        
        for line in lines[1:]:
            if not line.strip() or '---' in line:
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            total += 1
            
            status = None
            for part in parts[1:]:
                if part in ['Succeeded', 'Running', 'Pending', 'Failed']:
                    status = part
                    break
            
            if status == 'Failed':
                raise RuntimeError(f"任务 {parts[0]} 执行失败!")
            if status == 'Succeeded':
                succeeded += 1
            
            for i, part in enumerate(parts):
                if part == 'min' and i > 0:
                    try:
                        runtimes.append(int(parts[i-1]))
                    except:
                        pass
        
        return succeeded, total, runtimes
    except RuntimeError:
        raise
    except Exception as e:
        print(f"获取训练任务状态失败: {e}")
        return 0, 0, []


def check_all_inference_completed():
    """检查所有推理任务是否已完成，返回 (是否全部完成, 已完成数, 总数)"""
    try:
        result = subprocess.run('kubectl get inferencejobs', shell=True, capture_output=True, text=True)
        lines = result.stdout.strip().split('\n')
        
        if len(lines) <= 1:
            return True, 0, 0
        
        total = 0
        succeeded = 0
        
        for line in lines[1:]:
            if not line.strip():
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            total += 1
            
            # 状态列通常在第二列
            status = parts[1] if len(parts) > 1 else ''
            # Running/Starting/Pending表示还在运行，其他（Succeeded/空/Completed）表示完成
            if status not in ['Running', 'Starting', 'Pending']:
                succeeded += 1
        
        return succeeded == total and total > 0, succeeded, total
    except Exception as e:
        print(f"检查推理任务状态失败: {e}")
        return False, 0, 0


def copy_inference_logs(nodenum):
    """从所有节点拷贝推理日志文件，使用sshpass自动输入密码"""
    SSH_PASSWORD = "20030204"
    
    # 清理并创建本地目录
    if os.path.exists('./inference_logs'):
        shutil.rmtree('./inference_logs')
    os.makedirs('./inference_logs')
    
    print(f"\n从 {nodenum} 个节点拷贝推理日志...")
    
    for node_id in range(1, nodenum + 1):
        try:
            # 先将文件拷贝到临时目录
            temp_dir = f'./inference_logs/temp_node{node_id}'
            os.makedirs(temp_dir, exist_ok=True)
            
            # 使用sshpass自动输入密码，先拷贝到临时目录
            cmd = f'sshpass -p "{SSH_PASSWORD}" scp -o StrictHostKeyChecking=no root@node{node_id}:{EXAMPLES_PATH}/* {temp_dir}/'
            result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
            
            if result.returncode == 0:
                # 重命名文件，添加节点前缀
                files = os.listdir(temp_dir)
                renamed_count = 0
                for filename in files:
                    old_path = os.path.join(temp_dir, filename)
                    # 为文件名添加节点前缀
                    new_filename = f"node{node_id}_{filename}"
                    new_path = os.path.join('./inference_logs', new_filename)
                    shutil.move(old_path, new_path)
                    renamed_count += 1
                
                # 删除临时目录
                os.rmdir(temp_dir)
                print(f"  从 node{node_id} 拷贝成功 ({renamed_count} 个文件)")
            else:
                # 如果没有文件或连接失败，显示警告但不中断
                if "No such file or directory" in result.stderr:
                    print(f"  node{node_id}: 没有日志文件")
                else:
                    print(f"  node{node_id}: 拷贝失败 - {result.stderr.strip()}")
                # 清理临时目录
                if os.path.exists(temp_dir):
                    shutil.rmtree(temp_dir)
        except Exception as e:
            print(f"  node{node_id}: 异常 - {e}")
            # 清理临时目录
            temp_dir = f'./inference_logs/temp_node{node_id}'
            if os.path.exists(temp_dir):
                shutil.rmtree(temp_dir)


def calculate_avg_waiting_time():
    """
    通过 kubectl get infjobs -o json 获取所有推理任务的 waitingTimeS，
    计算并输出平均等待时间（秒）
    """
    try:
        result = subprocess.run(
            'kubectl get infjobs -o json',
            shell=True, capture_output=True, text=True
        )
        data = json.loads(result.stdout)
        items = data.get('items', [])

        if not items:
            print("警告: 没有找到任何推理任务")
            return None

        waiting_times = []
        for item in items:
            name = item.get('metadata', {}).get('name', 'unknown')
            wt = item.get('status', {}).get('waitingTimeS')
            if wt is not None:
                waiting_times.append(float(wt))
                print(f"  {name}: waitingTimeS = {wt:.2f} s")
            else:
                print(f"  {name}: waitingTimeS 未记录（可能尚未被调度）")

        if waiting_times:
            avg_wt = sum(waiting_times) / len(waiting_times)
            print(f"\n推理任务等待时间统计:")
            print(f"  推理任务数: {len(waiting_times)}")
            print(f"  平均等待时间: {avg_wt:.2f} s")
            print(f"  最小等待时间: {min(waiting_times):.2f} s")
            print(f"  最大等待时间: {max(waiting_times):.2f} s")
            return avg_wt
        else:
            print("警告: 没有任何推理任务记录了 waitingTimeS")
            return None

    except Exception as e:
        print(f"计算平均等待时间失败: {e}")
        return None


def calculate_avg_batch_time(expected_count):
    """计算所有JSON文件中 avg_batch_time_ms 的平均值"""
    json_dir = './inference_logs'
    if not os.path.exists(json_dir):
        print("错误: inference_logs 目录不存在")
        return None
    
    json_files = [f for f in os.listdir(json_dir) if f.endswith('.json')]
    
    if not json_files:
        print("警告: 没有找到JSON文件")
        return None
    
    print(f"\n找到 {len(json_files)} 个推理结果文件")
    
    batch_times = []
    for json_file in json_files:
        filepath = os.path.join(json_dir, json_file)
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)
                avg_time = data.get('avg_batch_time_ms')
                if avg_time is not None:
                    batch_times.append(avg_time)
                    print(f"  {json_file}: avg_batch_time_ms = {avg_time}")
        except Exception as e:
            print(f"  {json_file}: 读取失败 - {e}")
    
    if batch_times:
        avg_result = sum(batch_times) / len(batch_times)
        print(f"\n推理性能统计:")
        print(f"  推理任务数: {len(batch_times)}")
        print(f"  平均批处理时间: {avg_result:.2f} ms")
        print(f"  最小批处理时间: {min(batch_times):.2f} ms")
        print(f"  最大批处理时间: {max(batch_times):.2f} ms")
        return avg_result
    else:
        print("警告: 没有有效的avg_batch_time_ms数据")
        return None


def save_training_completion_times(start_time, output_file='training_completion_times.txt'):
    """读取并保存所有训练任务的完成时间到文件"""
    try:
        result = subprocess.run(LS_CMD, shell=True, capture_output=True, text=True)
        lines = result.stdout.strip().split('\n')
        
        task_times = []
        
        for line in lines[1:]:
            if not line.strip() or '---' in line:
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            
            task_name = parts[0]
            status = None
            runtime = None
            
            # 查找状态
            for part in parts[1:]:
                if part in ['Succeeded', 'Running', 'Pending', 'Failed']:
                    status = part
                    break
            
            # 查找运行时间
            for i, part in enumerate(parts):
                if part == 'min' and i > 0:
                    try:
                        runtime = int(parts[i-1])
                    except:
                        pass
                    break
            
            if status and runtime is not None:
                task_times.append({
                    'name': task_name,
                    'status': status,
                    'runtime': runtime
                })
        
        # 保存到文件
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("训练任务完成时间统计\n")
            f.write("=" * 60 + "\n")
            f.write(f"统计时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"任务总数: {len(task_times)}\n")
            f.write("=" * 60 + "\n\n")
            
            f.write(f"{'任务名称':<30} {'状态':<15} {'完成时间(分钟)':<15}\n")
            f.write("-" * 60 + "\n")
            
            total_time = 0
            succeeded_count = 0
            
            for task in task_times:
                f.write(f"{task['name']:<30} {task['status']:<15} {task['runtime']:<15}\n")
                if task['status'] == 'Succeeded':
                    total_time += task['runtime']
                    succeeded_count += 1
            
            f.write("-" * 60 + "\n")
            if succeeded_count > 0:
                avg_time = total_time / succeeded_count
                f.write(f"\n成功任务数: {succeeded_count}\n")
                f.write(f"总运行时间: {total_time} 分钟\n")
                f.write(f"平均完成时间: {avg_time:.2f} 分钟\n")
                f.write(f"所有训练任务完成时间: {(time.time()-start_time)/60:.2f} 分钟\n")

        abs_path = os.path.abspath(output_file)
        print(f"\n训练任务完成时间已保存到: {abs_path}")
        print(f"  任务总数: {len(task_times)}")
        if succeeded_count > 0:
            print(f"  成功任务数: {succeeded_count}")
            print(f"  平均完成时间: {avg_time:.2f} 分钟")
        
        return task_times
        
    except Exception as e:
        print(f"保存训练任务完成时间失败: {e}")
        return None


def copy_gpu_csv():
    """拷贝GPU利用率CSV文件到当前目录"""
    # 检查源文件是否存在
    if not os.path.exists(GPU_CSV_SOURCE):
        print(f"错误: 源文件不存在: {GPU_CSV_SOURCE}")
        print("请确认GPU监控正在运行并写入数据")
        return None
    
    try:
        dest = './' + GPU_CSV_NAME
        shutil.copy2(GPU_CSV_SOURCE, dest)
        
        # 获取绝对路径并确认文件大小
        abs_path = os.path.abspath(dest)
        size = os.path.getsize(dest)
        print(f"已拷贝GPU利用率数据到: {abs_path}")
        print(f"文件大小: {size} bytes")
        return dest
    except Exception as e:
        print(f"拷贝GPU数据失败: {e}")
        return None


def read_gpu_data(csv_file):
    """读取GPU利用率数据"""
    times = []
    utils = []
    with open(csv_file, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            times.append(float(row['time']))
            utils.append(float(row['avg_gpu_util']))
    return times, utils


def smooth_data(x, y, window_size=5):
    """使用移动平均平滑数据"""
    if len(y) < window_size:
        return x, y
    kernel = np.ones(window_size) / window_size
    y_smooth = np.convolve(y, kernel, mode='same')
    return x, y_smooth


def plot_gpu_utilization(times, utils):
    """绘制GPU利用率曲线"""
    times_smooth, utils_smooth = smooth_data(times, utils, window_size=5)
    times_min = [t / 60.0 for t in times_smooth]
    
    plt.figure(figsize=(12, 6))
    
    # 平滑曲线
    plt.plot(times_min, utils_smooth, 'b-', linewidth=2, label='GPU Utilization')
    
    plt.xlabel('Time (minutes)', fontsize=12)
    plt.ylabel('Average GPU Utilization (%)', fontsize=12)
    plt.title('Cluster GPU Utilization Over Time', fontsize=14)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.ylim(0, 105)
    
    # 平均线
    avg_util = sum(utils) / len(utils)
    plt.axhline(y=avg_util, color='r', linestyle='--', 
                label=f'Average: {avg_util:.2f}%')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('gpu_utilization_curve.png', dpi=150)
    print(f"图表已保存: gpu_utilization_curve.png")
    
    return avg_util


def training_monitor_thread(start_time, training_tasks_count, stop_event):
    """
    训练任务监控线程，每30秒检测一次训练任务是否全部完成
    当所有训练任务完成时，保存完成时间并停止监控
    
    Args:
        start_time: 任务开始时间
        training_tasks_count: 训练任务总数
        stop_event: 线程停止事件
    """
    prev_complete = False
    
    while not stop_event.is_set():
        try:
            if not prev_complete:
                train_succeeded, train_total, runtimes = get_task_status()
                if train_total == training_tasks_count and train_succeeded == train_total:
                    prev_complete = True
                    print(f"\n[监控线程] 检测到所有训练任务已完成，正在保存结果...")
                    save_training_completion_times(start_time)
                    print(f"[监控线程] 训练任务完成时间已保存")
                    # 完成后停止监控
                    break
            
            # 等待30秒或直到收到停止信号
            stop_event.wait(30)
            
        except Exception as e:
            print(f"[监控线程] 检测出错: {e}")
            stop_event.wait(30)
    
    print("[监控线程] 已停止")


def main():
    parser = argparse.ArgumentParser(description='工作负载任务提交和监控脚本')
    parser.add_argument('--nodenum', type=int, required=False, 
                        help='节点数量，用于拷贝推理日志')
    args = parser.parse_args()
    
    # 检查是否指定了nodenum
    if args.nodenum is None:
        print("错误: 必须指定 --nodenum 参数 (节点数量)")
        print("用法: python3 run_workload.py --nodenum <节点数>")
        exit(1)
    
    # 读取测试任务
    tasks = []
    with open(CSV_NAME, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            tasks.append({
                'name': row['name'],
                'time': int(row['time']),
                'application': row['application']
            })
    
    tasks.sort(key=lambda x: x['time'])
    base_time = tasks[0]['time'] if tasks else 0
    
    # 统计任务类型
    training_tasks = [t for t in tasks if t['application'] != 'inference']
    inference_tasks = [t for t in tasks if t['application'] == 'inference']
    
    print(f"共 {len(tasks)} 个任务:")
    print(f"  - 训练任务: {len(training_tasks)} 个")
    print(f"  - 推理任务: {len(inference_tasks)} 个")
    print(f"节点数量: {args.nodenum}")
    print(f"\n开始提交任务...")
    
    start_time = time.time()
    
    # 启动训练任务监控线程
    monitor_stop_event = threading.Event()
    if training_tasks:
        monitor_thread = threading.Thread(
            target=training_monitor_thread,
            args=(start_time, len(training_tasks), monitor_stop_event),
            daemon=True
        )
        monitor_thread.start()
        print("训练任务监控线程已启动")
    
    # 提交任务
    for task in tasks:
        expected_elapsed = task['time'] - base_time
        current_elapsed = time.time() - start_time
        wait_time = expected_elapsed - current_elapsed
        
        if wait_time > 0:
            time.sleep(wait_time)
        
        if task['application'] == 'inference':
            submit_inference_task()
        else:
            submit_task(task['application'])

    print("\n所有任务提交完成，开始监控...")
    
    # 监控任务状态
    training_completed = False
    inference_completed = False
    if len(inference_tasks) == 0:
        inference_completed = True
    if len(training_tasks) == 0:
        training_completed = True
    count = 0 
    while True:
        try:
            # 检查训练任务
            if not training_completed:
                train_succeeded, train_total, runtimes = get_task_status()
                if train_total > 0 and train_succeeded == train_total:
                    training_completed = True
            
            # 检查推理任务
            if not inference_completed and len(inference_tasks) > 0:
                all_done, inf_succeeded, inf_total = check_all_inference_completed()
                if all_done:
                    inference_completed = True
            elif len(inference_tasks) == 0:
                inference_completed = True
            
            # 显示当前状态
            status_msg = f"[{datetime.now().strftime('%H:%M:%S')}] "
            if not training_completed:
                status_msg += f"训练: {train_succeeded}/{train_total} 成功"
            else:
                status_msg += "训练: 完成"
            
            if len(inference_tasks) > 0:
                _, inf_succeeded, inf_total = check_all_inference_completed()
                status_msg += f" | 推理: {inf_succeeded}/{inf_total}"
            
            count+=1
            if(count % 60 ==0 ):
                print(status_msg)
            # 检查是否全部完成
            if training_completed and inference_completed:
                # print(f"[{datetime.now().strftime('%H:%M:%S')}] 训练任务全部完成: {train_succeeded}/{train_total}")
                # print(f"[{datetime.now().strftime('%H:%M:%S')}] 推理任务全部完成: {inf_succeeded}/{inf_total}")
                break
            
        except RuntimeError as e:
            print(f"\n错误: {e}")
            exit(1)
        
        time.sleep(30)
    
    print("\n✓ 所有任务已完成!")

    time.sleep(31)
    
    # 停止监控线程
    if training_tasks:
        monitor_stop_event.set()
        monitor_thread.join(timeout=5)
        print("训练任务监控线程已停止")
    
    # 计算任务统计
    if training_tasks:
        try:
            _, _, runtimes = get_task_status()
            if runtimes:
                avg_time = sum(runtimes) / len(runtimes)
                total_time = sum(runtimes)
                print(f"\n训练任务统计:")
                print(f"  平均完成时间: {avg_time:.2f} 分钟")
                print(f"  总运行时间: {total_time:.2f} 分钟")
        except:
            pass
    
    # 拷贝推理日志并计算平均批处理时间
    if inference_tasks:
        copy_inference_logs(args.nodenum)
        calculate_avg_batch_time(len(inference_tasks))
        print("\n正在统计推理任务等待时间...")
        calculate_avg_waiting_time()
    
    # 拷贝并绘制GPU利用率
    print("\n正在处理GPU利用率数据...")
    csv_file = copy_gpu_csv()
    if csv_file:
        times, utils = read_gpu_data(csv_file)
        print(f"读取了 {len(times)} 个数据点")
        avg_util = plot_gpu_utilization(times, utils)
        
        print(f"\nGPU利用率统计:")
        print(f"  调度周期: {times[-1]/60:.2f} 分钟")
        print(f"  平均利用率: {avg_util:.2f}%")
        print(f"  最大利用率: {max(utils):.2f}%")
        print(f"  最小利用率: {min(utils):.2f}%")


if __name__ == '__main__':
    main()
