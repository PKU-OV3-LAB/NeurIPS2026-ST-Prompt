# DomainNet (Symmetric 20%):
CUDA_VISIBLE_DEVICES=0 python main.py \
--dataset domain-net \
--output_path outputs/paper/table1_domain-net_symmetric20 \
--label_noise_type symmetric \
--label_noise_rate 0.2 \
--n_epochs 10 \
--lr 0.0006 \
--resize_train 224 \
--resize_test 224 \
--pool_size 150 \
--prompt_per_task 25 \
--prompt_num 8 \
--topN 3 \
--adapt_h 10.0 \
--lambda_pkci 1.0

# DomainNet (Symmetric 50%):
CUDA_VISIBLE_DEVICES=0 python main.py \
--dataset domain-net \
--output_path outputs/paper/table1_domain-net_symmetric50 \
--label_noise_type symmetric \
--label_noise_rate 0.5 \
--n_epochs 10 \
--lr 0.0006 \
--resize_train 224 \
--resize_test 224 \
--pool_size 150 \
--prompt_per_task 25 \
--prompt_num 8 \
--topN 3 \
--adapt_h 10.0 \
--lambda_pkci 0.1

# DomainNet (Symmetric 80%):
CUDA_VISIBLE_DEVICES=0 python main.py \
--dataset domain-net \
--output_path outputs/paper/table1_domain-net_symmetric80 \
--label_noise_type symmetric \
--label_noise_rate 0.8 \
--n_epochs 10 \
--lr 0.0006 \
--resize_train 224 \
--resize_test 224 \
--pool_size 150 \
--prompt_per_task 25 \
--prompt_num 8 \
--topN 3 \
--adapt_h 10.0 \
--lambda_pkci 0.1
