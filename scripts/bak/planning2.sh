# 规划路径
# DATE=240801
# CUDA_VISIBLE_DEVICES=1 ./scripts/planning2.sh
# "RoG-webqsp RoG-cwq medkgqa"
DATASET_LIST="medkgqa"
SPLIT="test"
BEAM_LIST="3" # "1 2 3 4 5"

DATA_PATH=/home/lx/datasets
PROMPT_PATH=prompts/general_plan_prompt.txt
MODEL_NAME=rog_med_llama3.1_240913_merged
MODEL_PATH=/home/lx/models/${MODEL_NAME}

for DATASET in $DATASET_LIST; do
    for N_BEAM in $BEAM_LIST; do
        python src/eval/1-planning.py \
        --model_name ${MODEL_NAME} \
        --model_path ${MODEL_PATH} \
        --data_path ${DATA_PATH} \
        -d ${DATASET} \
        --split ${SPLIT} \
        --n_beam ${N_BEAM} \
        --prompt_path ${PROMPT_PATH}
    done
done
