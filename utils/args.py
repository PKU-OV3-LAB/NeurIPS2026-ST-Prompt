# Copyright 2020-present, Pietro Buzzega, Matteo Boschini, Angelo Porrello, Davide Abati, Simone Calderara.
# All rights reserved.
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

from argparse import ArgumentParser
from datasets import NAMES as DATASET_NAMES
from models import get_all_models
# from backbone import get_supported_ptm
from utils.lr_scheduler import get_all_scheduler


# modularized arguments management
def add_experiment_args(parser: ArgumentParser) -> None:
    """
    Adds the arguments used by all the models.
    :param parser: the parser instance
    """
    parser.add_argument('--dataset', type=str, 
                        default="domain-net",
                        choices=DATASET_NAMES,
                        help='Which dataset to perform experiments on.')    
    parser.add_argument('--model', type=str,
                        default="stprompt_vit",
                        help='Model name.', choices=get_all_models())
    parser.add_argument('--lr', type=float, 
                        default=0.005,
                        # default=0.005,
                        help='Learning rate.')
    parser.add_argument('--lr_scheduler', type=str, choices=get_all_scheduler(), required=False, default='uniform',
                        help='Learning rate.')
    parser.add_argument('--batch_size', type=int, 
                        default=128,
                        help='Batch size.')
    parser.add_argument('--n_epochs', type=int, 
                        # default=2,
                        default=5,
                        help='The number of epochs for each task.')
    parser.add_argument('--base_n_epochs', type=int,
                        default=-1,
                        help='The number of epochs for task 0 when set to a positive value.')
    parser.add_argument('--new_n_epochs', type=int,
                        default=-1,
                        help='The number of epochs for tasks >= 1 when set to a positive value.')
    parser.add_argument('--new_lr', type=float,
                        default=-1,
                        help='Learning rate for tasks >= 1 when set to a positive value.')
    parser.add_argument('--late_new_start_task', type=int,
                        default=-1,
                        help='When set to a non-negative task id, tasks >= this id use late_new_n_epochs.')
    parser.add_argument('--late_new_n_epochs', type=int,
                        default=-1,
                        help='Epochs for late tasks when late_new_start_task is enabled.')
    parser.add_argument('--task_epoch_overrides', type=str,
                        default='',
                        help='Comma-separated task_id:epochs pairs, e.g. "0:40,2:30".')
    parser.add_argument('--topN', type=int, 
                        default=1,
                        help='The number of prompts to add.')
    parser.add_argument('--prompt_comp', action='store_true', 
                        default=True,
                        help='change the prompt to compositional prompt.')    
    parser.add_argument('--use_prompt_penalty_3', action='store_true', 
                        default=True,
                        help='use prompt penalty 3 to split the prompt pool.')
    
    parser.add_argument('--pool_size', type=int, 
                        default=-1,
                        help='The size of prompt pool.')
    parser.add_argument('--prompt_per_task', type=int, 
                        default=1,
                        help='the prompt num of per task.')
    parser.add_argument('--fuse_tau', type=float,
                        default=0.1,
                        help='Temperature parameter for distance-weighted prompt fusion (softmax tau).')
    parser.add_argument('--tau_pkci', type=float,
                        default=0.07,
                        help='Temperature parameter for PKCI contrastive loss.')
    parser.add_argument('--prompt_num', type=int, 
                        default=20,
                        help='The length of E-prompt.')
    # use gpu
    parser.add_argument('--use_gpu', type=bool, required=False, default=True, help='Define devices')
    parser.add_argument('--pltf', type=str, required=False, default="m", help='Define devices')
    parser.add_argument('--cuda', type=int, required=False, default=0, help='Define CUDA num')


def add_management_args(parser: ArgumentParser) -> None:
    parser.add_argument('--seed', type=int, 
                        default=0,
                        help='The random seed.')
    parser.add_argument('--notes', type=str, default=None,
                        help='Notes for this run.')
    parser.add_argument('--area', type=str, 
                        help="CV or NLP", default="CV")
    
    parser.add_argument('--prob_type', required=False, default="", type=str, choices=["proto", "final"],
                        help="conduct prototype based probing.")
    parser.add_argument("--prob_all_tasks", required=False, action="store_true", help="conduct probing for all tasks")
    parser.add_argument('--info', type=str, 
                        default='seed-0',
                        help='introduction.')
    parser.add_argument('--output_path', type=str, 
                        default='./output')
    parser.add_argument('--resume_task', type=int, default=0,
                        help='Resume training from the given task id (0-based). '
                             'When > 0, loads saved states from task (resume_task - 1) and continues from resume_task.')
    parser.add_argument('--use_ema', action='store_true',
                        default=False,
                        help='whether to use ema')
    parser.add_argument('--ema_beta', type=float,
                        default=0.9999,
                        help='the beta value of ema')
    parser.add_argument('--use_ema_c', action='store_true',
                        default=True,
                        help='whether to use ema for classifier')
    
    
    
    parser.add_argument('--ema_beta_c', type=float,
                        default=0.9999,
                        help='the beta value of ema for classifier')
    parser.add_argument('--update_ema_c', type=str,
                        default='batch',
                        help='the update frequency of ema_c')
    parser.add_argument('--update_ema_g', type=str,
                        default='batch',
                        help='the update frequency of ema_g')
    parser.add_argument('--adapt_ema_c', action='store_true',
                        default=True,
                        help='whether to use adaptive ema for classifier')
    parser.add_argument('--adapt_h', type=float,
                        default=10,
                        help='whether to use adaptive ema for classifier')
    parser.add_argument('--test_fuse_c', action='store_true',
                        default=False,
                        help='fuse the train and ema classifier in testing')

    parser.add_argument('--train_fuse_c', action='store_true',
                        default=False,
                        help='fuse the train and ema classifier in training')
    parser.add_argument('--fuse_prompt', action='store_true',
                        default=True,
                        help='fuse the selected N E-Prompt')
    
    parser.add_argument('--freeze_g_prompt', action='store_true',
                        default=False,
                        help='freeze the G-Prompt after task 1')
    parser.add_argument('--save_prompt', action='store_true',
                        default=True,
                        help='save the prompt (general_prompt and prompt pool)')
    parser.add_argument('--save_model', action='store_true',
                        default=True,
                        help='save the model')
    parser.add_argument('--save_ema', action='store_true',
                        default=True,
                        help='save the ema')

 
    
    parser.add_argument('--csv_log', action='store_true',
                        default=True,
                        help='Enable csv logging')
    parser.add_argument('--tensorboard', action='store_true',
                        default=False,
                        help='Enable tensorboard logging')
    parser.add_argument('--validation', action='store_true',
                        help='Test on the validation set')
 

    
    # # use gpu
    # parser.add_argument('--use_gpu', type=bool, required=False, default=True, help='Define devices')
    parser.add_argument('--resize_train', type=int, default=-1, help="")
    parser.add_argument('--resize_test', type=int, default=-1, help="")
                   
    
    parser.add_argument('--greedy_init', action='store_true',
                        default=True,
                        help="use greedy search to initialize prompts")
        
    parser.add_argument('--ema_after_domain_2', action='store_true', help="ema_after_domain_2")
    
    
    parser.add_argument('--evaluate', action='store_true', help="test the pretrained model")
    parser.add_argument('--dump_correct_predictions', action='store_true', default=False)
    parser.add_argument('--dump_only_new_domains', type=int, default=1)
    
    
    parser.add_argument('--aux_weight', type=float, default=0.0,help="weight of the mix-prompt guided loss")
    parser.add_argument('--tau', type=float, default=0.01,help="temperature parameter of mix prompt weight")
    
    # ==========================
    # ST-Prompt Core Params
    # ==========================
    parser.add_argument('--agce_q', type=float, default=0.55, help="q parameter for AGCE Loss (0 < q <= 1)")
    parser.add_argument('--lambda_pkci', type=float, default=0.1, help="weight for PKCI contrastive loss")
    
    # Ablation
    parser.add_argument('--disable_skt', '--disable_rkt', dest='disable_skt', action='store_true', help="Ablation: Disable Synergistic Knowledge Transmission")
    
    
    parser.add_argument('--query_pos', type=int, default=-1, help="query token position (-1 for mean patch tokens)")
    
    parser.add_argument('--e_s', type=int, default=2,help="temperature parameter of mix prompt weight")
    parser.add_argument('--e_e', type=int, default=11,help="temperature parameter of mix prompt weight")
    parser.add_argument('--label_noise_type', type=str, default='none',
                        choices=['none', 'symmetric', 'asymmetric'],
                        help='label noise type for training set')
    parser.add_argument('--label_noise_rate', type=float, default=0.0,
                        choices=[0.0, 0.2, 0.5, 0.8],
                        help='label noise ratio')
    parser.add_argument('--label_noise_seed', type=int, default=3407,
                        help='random seed for label noise generation')
    
    
    
