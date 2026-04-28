import struct
import os
import time
# 共享内存文件路径（根据你的实际情况修改）
shm_path = "/tmp/gpucolo_shm/control_mps_0.dat"


with open(shm_path, 'rb') as f:
    file_size = os.path.getsize(shm_path)
    print(f"正在读取共享内存文件: {shm_path}")
    print(f"共享内存文件大小: {file_size} 字节")
    read_data = f.read(16)
    read_mps_percentage, read_total_latency, read_timestamp = struct.unpack('=idi', read_data)
    print(f"读取的 MPS百分比: {read_mps_percentage}")
    print(f"读取的 总延迟: {read_total_latency}")
    print(f"读取的 时间戳: {read_timestamp}")