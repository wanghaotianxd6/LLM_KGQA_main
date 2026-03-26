DATE=2407010
# CUDA_VISIBLE_DEVICES=1 ./scripts/rog-reasoning.sh
# "RoG-webqsp RoG-cwq"
DATASET_LIST="RoG-webqsp"
BEAM_LIST="3" # "1 2 3 4 5"
SPLIT="test"

DATA_PATH=/home/lx/datasets
PROMPT_PATH=prompts/llama2_predict.txt
RULE_NAME=rog_qwen2_240704_merged
MODEL_NAME=RoG
MODEL_PATH=/home/lx/models/${MODEL_NAME}

for DATA_NAME in $DATASET_LIST; do
    for N_BEAM in $BEAM_LIST; do
        RULE_PATH=results/gen_rule_path/${DATA_NAME}/${RULE_NAME}/${SPLIT}/predictions_${N_BEAM}_False.jsonl
        PREDICT_PATH=results/QA_${DATE}_check/${DATA_NAME}+R-${RULE_NAME}+M-${MODEL_NAME}
        python src/qa_prediction/predict_answer.py \
            --model_path ${MODEL_PATH} \
            --model_name ${MODEL_NAME} \
            --data_path ${DATA_PATH} \
            -d ${DATA_NAME} \
            --prompt_path ${PROMPT_PATH} \
            --add_rule \
            --rule_path ${RULE_PATH} \
            --predict_path ${PREDICT_PATH}
    done
done
