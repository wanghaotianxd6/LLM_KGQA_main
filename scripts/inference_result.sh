DATE=250611
# CUDA_VISIBLE_DEVICES=0 ./scripts/inference_result.sh
# CUDA_VISIBLE_DEVICES=1 ./scripts/inference_result.sh

DATASET_LIST="webqsp cwq"  # "RoG-webqsp RoG-cwq medkgqa pql"
BEAM_LIST="3" # "1 2 3 4 5"
SPLIT="test"

DATA_DIR=/home/lx/data_kgqa/dataset
PROMPT_PATH=prompts/general_prompt.txt
RULE_NAME=RoG
MODEL_NAME=kgqa-llama-3.1-8B-250410-merged
MODEL_PATH=/home/lx/models_original/${MODEL_NAME}

for DATA_NAME in $DATASET_LIST; do
    for N_BEAM in $BEAM_LIST; do
        RULE_PATH=/home/lx/kgqa_results/PATH/${DATA_NAME}/${RULE_NAME}/${SPLIT}/predictions_${N_BEAM}_False.jsonl
        PREDICT_DIR=/home/lx/kgqa_results/QA/${DATA_NAME}/${DATE}+R-${RULE_NAME}+M-${MODEL_NAME}+${SPLIT}
        python -m src.evaluation.inference_result \
            --model_name_or_path ${MODEL_PATH} \
            --dataset_dir ${DATA_DIR} \
            --dataset_name "${DATA_NAME}" \
            --prompt_path ${PROMPT_PATH} \
            --rule_path "${RULE_PATH}" \
            --predict_dir "${PREDICT_DIR}" \
            --add_rule \
            --n_cpus 1
    done
done
