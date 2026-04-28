import struct
import os
import time
# 共享内存文件路径（根据你的实际情况修改）
shm_path = "/tmp/gpucolo_shm/control_mps_0.dat"

# 要写入的值
mps_percentage = 80        # MPS百分比 (int)
total_latency = 0.0           # 总延迟 (double，注意是浮点数)
timestamp = int(time.time())       # 时间戳 (int)

# 打包成二进制数据（=idi 格式，16字节，无填充）
data = struct.pack('=idi', mps_percentage, total_latency, timestamp)

# 写入文件
with open(shm_path, 'wb') as f:
    f.write(data)

with open(shm_path, 'rb') as f:
    file_size = os.path.getsize(shm_path)
    print(f"正在读取共享内存文件: {shm_path}")
    print(f"共享内存文件大小: {file_size} 字节")
    read_data = f.read(16)
    read_mps_percentage, read_total_latency, read_timestamp = struct.unpack('=idi', read_data)
    assert read_mps_percentage == mps_percentage
    assert read_total_latency == total_latency
    assert read_timestamp == timestamp

# 验证写入结果
print(f"✓ 数据已写入: {shm_path}")
print(f"  MPS百分比: {mps_percentage}")
print(f"  总延迟: {total_latency}")
print(f"  时间戳: {timestamp}")
print(f"  文件大小: {os.path.getsize(shm_path)} 字节")