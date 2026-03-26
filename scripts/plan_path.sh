# 规划路径
# DATE=250328
# CUDA_VISIBLE_DEVICES=0 ./scripts/plan_path.sh
# CUDA_VISIBLE_DEVICES=1 ./scripts/plan_path.sh

DATASET_LIST="pql"    # "RoG-webqsp RoG-cwq medkgqa pql2h"
SPLIT="test"    # old test
BEAM_LIST="3"   # "1 2 3 4 5"

DATA_PATH=/home/lx/data_kgqa/dataset
#PROMPT_PATH=prompts/general_plan_prompt.txt
MODEL_NAME=pql-llama2-7B
MODEL_PATH=/home/lx/models/${MODEL_NAME}

for DATA_NAME in $DATASET_LIST; do
    for N_BEAM in $BEAM_LIST; do
        python -m src.evaluation.plan_path \
        --output_dir /home/lx/kgqa_results/PATH \
        --model_name ${MODEL_NAME} \
        --model_path ${MODEL_PATH} \
        --dataset_dir ${DATA_PATH} \
        --dataset_name "${DATA_NAME}" \
        --split ${SPLIT} \
        --n_beam "${N_BEAM}"
    done
done
