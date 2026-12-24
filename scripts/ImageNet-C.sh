# ImageNet-C (Symmetric 20%):
CUDA_VISIBLE_DEVICES=0 python main.py \
--dataset imagenet-c \
--output_path outputs/paper/table1_imagenet-c_symmetric20 \
--label_noise_type symmetric \
--label_noise_rate 0.2 \
--n_epochs 5 \
--lr 0.005 \
--resize_train 230 \
--resize_test 230 \
--pool_size 150 \
--prompt_per_task 10 \
--prompt_num 8 \
--topN 3 \
--adapt_h 5.0 \
--lambda_pkci 0.1

# ImageNet-C (Symmetric 50%):
CUDA_VISIBLE_DEVICES=0 python main.py \
--dataset imagenet-c \
--output_path outputs/paper/table1_imagenet-c_symmetric50 \
--label_noise_type symmetric \
--label_noise_rate 0.5 \
--n_epochs 5 \
--lr 0.005 \
--resize_train 230 \
--resize_test 230 \
--pool_size 150 \
--prompt_per_task 10 \
--prompt_num 8 \
--topN 3 \
--adapt_h 5.0 \
--lambda_pkci 0.1

# ImageNet-C (Symmetric 80%):
CUDA_VISIBLE_DEVICES=0 python main.py \
--dataset imagenet-c \
--output_path outputs/paper/table1_imagenet-c_symmetric80 \
--label_noise_type symmetric \
--label_noise_rate 0.8 \
--n_epochs 5 \
--lr 0.005 \
--resize_train 230 \
--resize_test 230 \
--pool_size 150 \
--prompt_per_task 10 \
--prompt_num 8 \
--topN 3 \
--adapt_h 5.0 \
--lambda_pkci 0.1
