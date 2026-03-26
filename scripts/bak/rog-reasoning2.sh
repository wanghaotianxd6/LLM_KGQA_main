DATE=240710
# CUDA_VISIBLE_DEVICES=1 ./scripts/rog-reasoning2.sh
# "RoG-webqsp RoG-cwq"
DATASET_LIST="RoG-webqsp"
BEAM_LIST="3" # "1 2 3 4 5"
SPLIT="test"

DATA_PATH=/home/lx/datasets
PROMPT_PATH=prompts/general_prompt.txt
RULE_NAME=rog_llama3_240701_merged
MODEL_NAME=rog_llama3_240701_merged
MODEL_PATH=/home/lx/models/${MODEL_NAME}

for DATA_NAME in $DATASET_LIST; do
    for N_BEAM in $BEAM_LIST; do
        RULE_PATH=results/gen_rule_path/${DATA_NAME}/${RULE_NAME}/${SPLIT}/predictions_${N_BEAM}_False.jsonl
        PREDICT_PATH=results/QA_${DATE}_${SPLIT}/${DATA_NAME}+R-${RULE_NAME}+M-${MODEL_NAME}
        python src/eval/2-reason.py \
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
