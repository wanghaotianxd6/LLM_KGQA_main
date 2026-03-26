### 安装 LLaMA Factory

```bash
git clone --depth 1 https://github.com/hiyouga/LLaMA-Factory.git
cd LLaMA-Factory
pip install -e ".[torch,metrics]"
```

### 数据准备

> 使用自定义数据集，更新 LLaMA Factory的 `data/dataset_info.json` 文件。

### 开始训练

```bash
## 微调
llamafactory-cli train ./my/train.yaml
NCCL_P2P_DISABLE="1" NCCL_IB_DISABLE="1" OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=0,1 llamafactory-cli train ./my/train.yaml  # 可用

## 合并
llamafactory-cli export ./my/merge.yaml

## 对话模式
llamafactory-cli chat ./my/inference.yaml

## API模式
API_PORT=9997 llamafactory-cli api ./my/inference.yaml
```
