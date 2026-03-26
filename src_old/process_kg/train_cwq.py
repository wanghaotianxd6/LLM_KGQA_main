from src.process_kg.graph_trainer import GraphPredictor, check_result

graph_trainer = GraphPredictor(
    dataset_name="cwq",
    algorithm_name="RotatE",
    ckpt_date='241219'
)

train_result = graph_trainer.kg_train(1500, 20480)
# check_result(train_result)
# graph_trainer.train_txt2csv()
# graph_trainer.train_csv2reverse_mode()
# graph_trainer.train_csv2score()

# CUDA_VISIBLE_DEVICES=1 python src/process_kg/train_webqsp.py
