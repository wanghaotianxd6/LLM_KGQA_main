import pyarrow as pa
import pyarrow.parquet as pq
import numpy as np
import os

# 读取合并后的parquet文件
combined_table = pq.read_table('/home/lx/data_kgqa/dataset/pql/all.parquet')

# 获取总行数
total_rows = len(combined_table)
print(f"总数据量: {total_rows}")

# 设置分割比例 (train: 70%, validation: 15%, test: 15%)
train_ratio = 0.7
val_ratio = 0.15
test_ratio = 0.15

# 计算各部分的数据量
train_size = int(total_rows * train_ratio)
val_size = int(total_rows * val_ratio)
test_size = total_rows - train_size - val_size  # 剩余的分配给test，确保所有数据都被使用

print(f"训练集大小: {train_size}")
print(f"验证集大小: {val_size}")
print(f"测试集大小: {test_size}")

# 生成随机索引
np.random.seed(42)  # 设置随机种子以确保结果可重现
indices = np.random.permutation(total_rows)

# 分割索引
train_indices = indices[:train_size]
val_indices = indices[train_size:train_size + val_size]
test_indices = indices[train_size + val_size:]

# 按索引提取数据
train_table = combined_table.take(train_indices)
val_table = combined_table.take(val_indices)
test_table = combined_table.take(test_indices)

# 确保输出目录存在
output_dir = '/home/lx/data_kgqa/dataset/pql'
os.makedirs(output_dir, exist_ok=True)

# 保存分割后的数据集
pq.write_table(train_table, os.path.join(output_dir, 'train.parquet'))
pq.write_table(val_table, os.path.join(output_dir, 'validation.parquet'))
pq.write_table(test_table, os.path.join(output_dir, 'test.parquet'))

print("数据集分割完成！")
print(f"训练集保存至: {os.path.join(output_dir, 'train.parquet')}")
print(f"验证集保存至: {os.path.join(output_dir, 'validation.parquet')}")
print(f"测试集保存至: {os.path.join(output_dir, 'test.parquet')}")

# 验证分割结果
print("\n验证分割结果:")
train_check = pq.read_table(os.path.join(output_dir, 'train.parquet'))
val_check = pq.read_table(os.path.join(output_dir, 'validation.parquet'))
test_check = pq.read_table(os.path.join(output_dir, 'test.parquet'))

print(f"训练集实际大小: {len(train_check)}")
print(f"验证集实际大小: {len(val_check)}")
print(f"测试集实际大小: {len(test_check)}")
print(f"总计: {len(train_check) + len(val_check) + len(test_check)}")
print(f"原始数据总量: {total_rows}")
print(f"数据完整性检查: {'通过' if len(train_check) + len(val_check) + len(test_check) == total_rows else '失败'}")
