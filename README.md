## Usage

### Process dataset
```bash
python -m src.process.qa.build_align_qa_dataset --split all --remove_duplicate --n_cpus 4 -d webqsp
python -m src.process.qa.build_path --n_cpus 2 --data_list webqsp
python -m src.process.qa.build_qa --data_list webqsp
python -m src.process.sft.jsonl2json
```




```bash
conda activate rog
export PYTHONPATH=.
```
### 构建数据集
```bash
# Set PYTHONPATH
export PYTHONPATH=.
# 构建medkgqa数据集
python src/process_kg/medkgqa2standard_new.py
python check_helpers/check_empty_entities_in_jsonl.py
python src/process_kg/standard_jsonl2parquet.py
# Process dataset
python src/process_dataset/build_align_qa_dataset.py -d medkgqa --remove_duplicate
python src/process_dataset/preprocess_dataset_align.py
python src/process_dataset/preprocess_dataset_qa.py --use_a_entity
# Build sft dataset
python src/preprocess_sft/jsonl2json.py
```

```bash
# 测试GPU版本
export NX_CUGRAPH_AUTOCONFIG=True
NX_CUGRAPH_AUTOCONFIG=True CUDA_VISIBLE_DEVICES=1 python src/process_dataset/preprocess_dataset_qa.py --use_a_entity
```

### 测试
```bash
# 修改日期
./scripts/plan-and-reason.sh
CUDA_VISIBLE_DEVICES=1 ./scripts/plan_path.sh
CUDA_VISIBLE_DEVICES=1 ./scripts/inference_result.sh
```