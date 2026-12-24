
import torch
import torch.nn as nn
from torch.nn import functional as F
import transformers
from models.utils.continual_model import ContinualModel
from utils.per_buffer import PERBuffer
from utils.prompt_pool import PromptPool
from utils.args import *
from utils.ema import EMA_classifier
import math
import copy
import os
import numpy as np
import pickle
from torch.cuda.amp import autocast, GradScaler
import math
import os
import random
# from torch.optim.lr_scheduler import CosineAnnealingLR

scaler = GradScaler()

transformers.logging.set_verbosity(50)

def get_parser() -> ArgumentParser:
    parser = ArgumentParser(description='ST-Prompt')
    add_management_args(parser)
    add_experiment_args(parser)
    parser.add_argument('--pw',type=float,default=0.5,help='Penalty weight.')
    parser.add_argument('--freeze_clf',type=int,default=0,help='clf freeze flag')
    parser.add_argument('--init_type',type=str,
                        default='unif',
                        # default='default',
                        help='prompt & key initialization')

    return parser

# 模块1：可复用知识挖掘 Ψ_M(求相似度矩阵S0+贪心提示搜索 f_G)，每个 domain 来的时候通过 RKM 来初始化Prompt pool
def greedy_init(net, loader, prompt_list,key_list, task_id,prompt_per_task, query_pos=1 ):
    all_keys=key_list[0][:task_id*prompt_per_task]
    Sim_scores=[]
    
    all_keys=torch.stack(all_keys)
    all_keys=nn.functional.normalize(all_keys, dim=-1)
    print("all_keys", len(all_keys))
    for i, data in enumerate(loader):
        inputs, labels, not_aug_inputs = data
        inputs = inputs.cuda()
        with torch.no_grad():
            representations = net.forward_features(inputs)  # [128, 197, 768]
            if query_pos>=0:
                query = representations[:, query_pos, :]
            else:
                query = representations[:, 1:, :].mean(dim=1)
            
            query=nn.functional.normalize(query, dim=-1)
            Sim_scores.append(all_keys @ query.T)
    
    Sim_scores=(torch.cat(Sim_scores, dim=1)+1)/2
    
    print("Sim_scores", Sim_scores.shape)
    selected_ids=[]
    real_num=0
    for p_id in range(prompt_per_task):
        if len(selected_ids)>0:
            selected_scores=Sim_scores[selected_ids[:real_num]]
            # print("selected_ids",selected_ids)
            # print('selected_scores',selected_scores.shape)
            if len(selected_scores)>1:   
                selected_scores=(Sim_scores[selected_ids[:real_num]].max(0))[0].unsqueeze(0)
            # else:
            #     selected_scores=selected_scores.unsqueeze(0)
            overll_w=(Sim_scores-selected_scores).clamp(min=0.).sum(1)
            # print(overll_w)
        else:
            overll_w=Sim_scores.sum(1)
        
        if len(prompt_list[0])<5:   # for ImageNet-R
            selected_ids.append(torch.argmax(overll_w).item())
            real_num+=1        
        elif torch.all(0==overll_w):
            '''randomly select the remaining prompts'''
            # selected_ids +=[random.randint(0, prompt_per_task-1) for _ in range(prompt_per_task-len(selected_ids))]
            # break
            
            '''Select the most relevant prompts in order'''
            # Rest_sim=copy.deepcopy(Sim_scores)
            # Rest_sim[selected_ids]=0
            # overll_w=Rest_sim.sum(1)
            # selected_ids.append(torch.argmax(overll_w).item())
            
            # '''Firstly, select the prompt revelant enough, and select form the remaning prompts randomly when all remaining prompts are not revelant enough'''
            # Rest_sim=copy.deepcopy(Sim_scores)
            # Rest_sim=Rest_sim.sum(-1)
            # Rest_sim=Rest_sim-(Rest_sim[selected_ids]).mean()    # 得到已经被选的均值
            # Rest_sim[selected_ids]=0
            # overll_w=Rest_sim.clamp(min=0)
            # if torch.all(0==overll_w):
            #     selected_ids += random.choices(selected_ids, k=prompt_per_task-len(selected_ids))
            #     break
            # else:
            #     selected_ids.append(torch.argmax(overll_w).item())
            
            '''Select the remaining prompts from the recognized prompts'''
            # selected_ids += random.choices(selected_ids, k=prompt_per_task-len(selected_ids))
            # break
            '''generate the remaining prompts by interpolation'''
            two_id=random.choices(selected_ids[:real_num], k=2)
            # print(two_id)
            selected_ids.append(two_id)            
        else:
            selected_ids.append(torch.argmax(overll_w).item())
            real_num+=1
        # print(selected_ids)
    
    print("selected_ids",selected_ids)
    for l_i in range(12):
        for p_id in range(prompt_per_task):
            if isinstance(selected_ids[p_id], list):
                prompt_list[l_i][task_id*prompt_per_task+p_id].data=(prompt_list[l_i][selected_ids[p_id][0]]+prompt_list[l_i][selected_ids[p_id][1]])/2
                key_list[l_i][task_id*prompt_per_task+p_id].data=(key_list[l_i][selected_ids[p_id][0]]+key_list[l_i][selected_ids[p_id][1]])/2
            else:             
                prompt_list[l_i][task_id*prompt_per_task+p_id].data=copy.deepcopy(prompt_list[l_i][selected_ids[p_id]].data)
                key_list[l_i][task_id*prompt_per_task+p_id].data=copy.deepcopy(key_list[l_i][selected_ids[p_id]].data)
    
    return prompt_list, key_list
        
# My_Atten 类：仅用于可视化/调试的辅助模块，计算 q 与 k 的注意力矩阵；在 forward_attn 中被调用，不参与梯度更新与最终预测
class My_Atten(nn.Module):
    def __init__(self):
        super(My_Atten, self).__init__()    
    def forward(self, x,y):
        attn =  x@y.transpose(-2, -1)
        attn = attn.softmax(dim=-1)
        return attn
# 损失函数1：AGCEloss类  
class AGCELoss(nn.Module):
    def __init__(self, q=0.55):
        super(AGCELoss, self).__init__()
        self.q = q

    def forward(self, logits, labels):
        probs = F.softmax(logits, dim=1)
        probs = torch.clamp(probs, min=1e-7, max=1.0)
        P_y = probs.gather(1, labels.unsqueeze(1)).squeeze(1)
        loss = (1.0 - torch.pow(P_y, self.q)) / self.q
        return loss.mean()
# 损失函数2：Prompt-Query Contrastive loss类
def prompt_knowledge_contrastive_isolator_loss(query, prompt_keys, top_k_indices, tau=0.07):
    """
    PKCI: Cross-Domain Prompt Knowledge Contrastive Isolator
    """
    batch_size = query.shape[0]
    num_prompts = prompt_keys.shape[0]
    
    # 1. 计算 Query 和所有 Prompt Keys 的余弦相似度矩阵
    # 形状: [Batch, N_p]
    sim_matrix = F.cosine_similarity(query.unsqueeze(1), prompt_keys.unsqueeze(0), dim=-1)
    
    # 2. 除以温度系数
    sim_matrix = sim_matrix / tau
    
    # 3. 构建正负样本 Mask
    # mask: [Batch, N_p]，被选中的位置为 1，未选中的为 0
    pos_mask = torch.zeros_like(sim_matrix).scatter_(1, top_k_indices, 1.0)
    neg_mask = 1.0 - pos_mask
    
    # 4. 计算 Loss (使用 LogSumExp 技巧防止数值溢出/下溢导致 NaN)
    loss = 0.0
    for i in range(top_k_indices.shape[1]):
        pos_indices = top_k_indices[:, i] # [Batch]
        pos_sim = sim_matrix[torch.arange(batch_size), pos_indices] # [Batch]
        
        # 构建分母 Mask：只包含当前的 pos 和所有的 neg
        current_mask = neg_mask.clone()
        current_mask[torch.arange(batch_size), pos_indices] = 1.0
        
        # 屏蔽掉不需要计算的项（设为极其小的值，在 logsumexp 中会被忽略）
        masked_sim = sim_matrix.clone()
        masked_sim[current_mask == 0] = -1e9
        
        # log(exp(pos) / (exp(pos) + sum(exp(neg)))) = pos - logsumexp(masked_sim)
        log_prob = pos_sim - torch.logsumexp(masked_sim, dim=1)
        loss += -log_prob.mean()
        
    return loss / top_k_indices.shape[1]





#第一步：模块的初始化
class STPROMPTVIT(ContinualModel):
    NAME = 'stprompt_vit'
    def __init__(self, backbone, loss, args, transform):
        super(STPROMPTVIT, self).__init__(backbone, loss, args, transform)
        self.loss = AGCELoss(q=getattr(args, 'agce_q', 0.55))
        self.patch_embed = self.net.patch_embed                 # 保存patch_embed层引用
        self.pos_drop = self.net.pos_drop                      # 保存pos_drop层引用
        self.patch_drop = self.net.patch_drop                  # 保存patch_drop层引用
        self.norm_pre = self.net.norm_pre                      # 保存norm_pre层引用
        self.blocks = self.net.blocks                          # 保存transformer blocks引用
        self.norm = self.net.norm                              # 保存最终norm层引用
        self.fc_norm = self.net.fc_norm                        # 保存fc_norm层引用
        self.head_drop = self.net.head_drop                    # 保存head_drop层引用
        self.head = self.net.head                              # 保存分类头引用
        
        #初始化设定1：冻结backbone
        self.net.requires_grad_(False)                         # 冻结整个骨干网络
        self.patch_embed.requires_grad_(False)                 # 冻结patch_embed
        self.pos_drop.requires_grad_(False)                    # 冻结pos_drop
        self.patch_drop.requires_grad_(False)                  # 冻结patch_drop
        self.norm_pre.requires_grad_(False)                    # 冻结norm_pre
        self.blocks.requires_grad_(False)                      # 冻结所有blocks
        self.norm.requires_grad_(False)                        # 冻结最终norm
        self.fc_norm.requires_grad_(False)                     # 冻结fc_norm
        self.head_drop.requires_grad_(False)                   # 冻结head_drop
        
        #线性分类器是否参与梯度更新？
        if args.freeze_clf == 0: 
            self.head.requires_grad_(True)          # 解冻分类头，允许训练（默认情况，模型在训练中要学习底层 Prompt和顶层分类权重）
        else:                    
            self.head.requires_grad_(False)         # 冻结分类头，不参与训练
            
        self.learning_param = None                  # 待优化参数列表先置空

        self.lr = args.lr                           # 保存学习率
        self.args = args                            # 保存全局参数对象

        self.topN = self.args.topN                  # 取相似度最高的前 topN 个 prompt
        self.prompt_num = self.args.prompt_num      # 每个专家 prompt 的长度（token 数）
        self.gprompt_num = 4                        # 通用 prompt 长度（token 数）

        # 根据数据集设定 prompt pool 大小（每层）
        if self.args.pool_size != -1:
            self.pool_size = self.args.pool_size
        elif self.args.dataset == "seq-cifar100":
            self.pool_size = 10
        elif self.args.dataset == "domain-net":
            self.pool_size = 6
        elif self.args.dataset == "imagenet-c":
            self.pool_size = 15
        elif self.args.dataset == "imagenet-r":
            self.pool_size = 15

        self.layer_g = [0,1]                        # 附加通用 prompt 的层索引
        self.layer_e = [2,3,4]                      # 附加专家 prompt 的层索引
        if args.e_s>=0 and args.e_e>=0:
            self.layer_e=list(range(args.e_s,args.e_e+1))  # 允许自定义专家层范围
   
        #初始化 Prompt pool
        self.pool = PromptPool()
        self.pool.initPool(12,self.pool_size,self.prompt_num,768,768,self.device,embedding_layer=None,init_type=args.init_type)
        # 对应图中的 Prompt Pool / 可复用提示记忆 M_t
        self.general_prompt = [torch.rand((self.gprompt_num,768),requires_grad=True,device=self.device) for i in range(12)] #Lg = 5 in 

        # prompt num per task
        self.prompt_per_task = self.args.prompt_per_task
        self.init_opt(args)

        
      
        self.prompt_selected_train = []
        self.prompt_selected_sum_train = np.zeros((self.pool_size, ), dtype=int)
        self.prompt_selected_test = []
        self.prompt_selected_sum_test = np.zeros((self.pool_size, ), dtype=int)
        

        # init ema 
        if self.args.use_ema:
            self.backup = copy.deepcopy(self.general_prompt)
            self.general_prompt_ema = copy.deepcopy(self.general_prompt)
            self.decay = self.args.ema_beta
            self.ema_g_flag = True
        
        # init ema for classifier
        if self.args.use_ema_c:
            self.ema_c = EMA_classifier(self, self.args.ema_beta_c, args)
        
        if self.args.adapt_ema_c:
            self.g_before = copy.deepcopy(self.general_prompt[0:2])
            self.cnt = 0
            self.g_change = 0
            self.average_g_change = 0
            self.gamma = 0
               
        
        self.my_atten=My_Atten()
    
    def re_init_ema(self):
        # init ema 
        if self.args.use_ema:
            self.backup = copy.deepcopy(self.general_prompt)
            self.general_prompt_ema = copy.deepcopy(self.general_prompt)
            self.decay = self.args.ema_beta
            self.ema_g_flag = True
        
        # init ema for classifier
        if self.args.use_ema_c:
            self.ema_c=None
            self.ema_c = EMA_classifier(self, self.args.ema_beta_c, self.args)
        
        if self.args.adapt_ema_c:
            self.g_before = copy.deepcopy(self.general_prompt[0:2])
            self.cnt = 0
            self.g_change = 0
            self.average_g_change = 0
            self.gamma = 0
    def init_opt(self,args,task_id=-1, loader=None):
        # print("key_list lenth",len(self.pool.key_list))
        # print("key_list[i] lenth",len(self.pool.key_list[0]))
        # print("key_list[i][j] shape",self.pool.key_list[0][0].shape)
        
        # print("prompt_list lenth",len(self.pool.prompt_list))
        print("prompt_list[i] lenth",len(self.pool.prompt_list[0]))
        print("prompt_list[i][j] shape",self.pool.prompt_list[0][0].shape)
        print("topn",self.topN)
        
        self.old_model=None
               
        if task_id>=0:
            # self.old_model.ema_before_eval(task_id)
            self.old_model=copy.deepcopy(self)
            self.old_model.eval()
            if task_id>0:
                if not (self.args.ema_after_domain_2 and 1==task_id): # 设置第一个域不进行ema
                    self.old_model.ema_before_eval(task_id)
        
                for i in range(12):
                    self.old_model.pool.key_list[i]=self.old_model.pool.key_list[i][:task_id * self.prompt_per_task]
                    self.old_model.pool.prompt_list[i]=self.old_model.pool.prompt_list[i][:task_id * self.prompt_per_task]
            
        
        # 图(a) Ψ_M：将历史知识迁移到新域，初始化新域 prompts
        if task_id>0:
            if args.greedy_init:
                self.pool.prompt_list, self.pool.key_list=greedy_init(self.net, loader, self.pool.prompt_list,
                                                        self.pool.key_list, task_id,self.prompt_per_task ,query_pos=self.args.query_pos)

                                
        if task_id >= 0:
            start_idx = task_id * self.prompt_per_task
            end_idx = (task_id + 1) * self.prompt_per_task
            key_list = [layer_k[j] for layer_k in self.pool.key_list for j in range(start_idx, min(end_idx, len(layer_k)))]
            prompt_list = [layer_p[j] for layer_p in self.pool.prompt_list for j in range(start_idx, min(end_idx, len(layer_p)))]
        else:
            key_list = [e for layer_k in self.pool.key_list for e in layer_k]
            prompt_list = [e for layer_p in self.pool.prompt_list for e in layer_p]

        if args.freeze_clf == 0:
            self.learning_param = key_list+prompt_list+list(self.head.parameters())+self.general_prompt
            self.opt = torch.optim.AdamW(params=self.learning_param,lr=self.lr)
        else:
            self.learning_param = key_list+prompt_list+self.general_prompt
            self.opt = torch.optim.AdamW(params=self.learning_param,lr=self.lr)
    def shuffle_prompt(self,task_id):
        for t_id in range(task_id): 
            # indices=torch.range(0,self.prompt_num)
            N_p=self.prompt_num//2
            indices = torch.randperm(N_p).cuda() 
            indices=torch.cat((indices,indices+N_p))
            print("prompt shufle order:",indices)
            
            for i in range(12):
                for j in range(t_id * self.prompt_per_task, (t_id+1) * self.prompt_per_task):
                    # print(self.pool.prompt_list[i][j].shape)
                    self.pool.prompt_list[i][j].data=self.pool.prompt_list[i][j][indices].data
                              
    # ! untouched
    def similarity(self, pool, q, k, topN, task_id):
        # 图(a) f_R：提示-数据关系提取
        # 计算 query 与 prompt keys 的距离矩阵，并取 TopK 候选
        q = nn.functional.normalize(q, dim=-1)
        k = nn.functional.normalize(k, dim=-1)

        sim = torch.matmul(q, k.T)  # (B, T)
        if self.args.use_prompt_penalty_3 and (self.net.training == True or task_id is not None):
            mask = torch.zeros(sim.shape[1], device=sim.device)
            start_idx = task_id * self.prompt_per_task
            end_idx = (task_id + 1) * self.prompt_per_task
            
            # Ensure we don't index out of bounds
            start_idx = min(start_idx, sim.shape[1])
            end_idx = min(end_idx, sim.shape[1])
            
            mask[start_idx : end_idx] = 1
            sim = sim * mask
            dist = 1 - sim 
            
            dist[:, :start_idx] = 2
            if end_idx < sim.shape[1]:
                dist[:, end_idx:] = 2
        
        else:
            dist = 1 - sim

        if dist.shape[1] < topN:
            print(f"DEBUG: dist.shape[1] ({dist.shape[1]}) < topN ({topN}). task_id={task_id}, sim.shape={sim.shape}")
            # Fallback if pool is smaller than topN
            actual_topN = dist.shape[1]
            if actual_topN == 0:
                # Edge case: empty pool
                return torch.zeros(q.shape[0], topN, device=q.device), torch.zeros(q.shape[0], topN, dtype=torch.long, device=q.device)
            val, idx = torch.topk(dist, actual_topN, dim=1, largest=False)
        else:
            val, idx = torch.topk(dist, topN, dim=1, largest=False)

        dist_pick = []
        for b in range(idx.shape[0]):
            pick = []
            for i in range(idx.shape[1]):
                pick.append(dist[b][idx[b][i]])
            dist_pick.append(torch.stack(pick))

        dist = torch.stack(dist_pick)

        # print("dist:", dist.shape)
        return dist, idx
        
    def getPrompts(self,layer,pool,keys, distance):
        # 图中 Prompt Fusion：按层取通用提示或专家提示
        B = keys.shape[0]
        topN = keys.shape[1]

        if layer in self.layer_g:
            prompts = self.general_prompt[layer].unsqueeze(0).repeat(B,1,1)
            return prompts
        
        elif layer in self.layer_e:
            pTensor = torch.stack(pool.prompt_list[layer])
            T, Lp, Dp = pTensor.shape

            # ! selectedKeys: (Batch_size, topN)
            prompts = pTensor[keys,:,:]  # ! (B, topN, Lp, Dp)
            # print("prompts:", prompts.shape)
            if self.args.fuse_prompt:
                # 优化: 距离加权融合 (Distance-weighted Prompt Fusion)
                # 使用 Softmax 将 distance (距离越小，权重越大) 转换为归一化权重
                # tau 设为 0.1 控制权重的平滑度
                weights = F.softmax(-distance / self.args.fuse_tau, dim=1) # (B, topN)
                weights = weights.view(B, topN, 1, 1) # 扩展维度以匹配 prompts (B, topN, Lp, Dp)
                
                prompts = torch.sum(prompts * weights, dim=1) # (B, Lp, Dp)
                prompts = prompts.reshape(B,-1,Dp)   # ! (B, Lp, Dp)
               
                return prompts
            # input()
            elif self.args.prompt_comp:
                half = int(Lp/2)                
                prompts_k = prompts[:,:,:half,:].reshape(B, -1, Dp)
                prompts_v = prompts[:,:,half:,:].reshape(B, -1, Dp)
                prompts = torch.cat((prompts_v, prompts_k), dim=1)
                
                return prompts
            prompts = prompts.reshape(B,-1,Dp)   # ! (B, topN*Lp, Dp)
            
            return prompts

        else:
            return None
    
    
    def forward_attn(self, Block, x, prompts):
        Attn = Block.attn
        B, N, C = x.shape     
        
        qkv_q = Attn.qkv(x).reshape(B, N, 3, Attn.num_heads, Attn.head_dim).permute(2, 0, 3, 1, 4)
        # q, k, v = qkv.unbind(0)
        q, _, _ = qkv_q.unbind(0)
        # print("prompts shape:",prompts.shape)
        half = int(prompts.shape[1]/2)
        qkv_k = torch.cat([x[:,0,:].unsqueeze(1), prompts[:, :half ,:] , x[:,1:,:]], 1)
        qkv_k = Attn.qkv(qkv_k).reshape(B, -1, 3, Attn.num_heads, Attn.head_dim).permute(2, 0, 3, 1, 4)
        _, k, _ = qkv_k.unbind(0)
        qkv_v = torch.cat([x[:,0,:].unsqueeze(1), prompts[:, half: ,:] , x[:,1:,:]], 1)
        qkv_v = Attn.qkv(qkv_v).reshape(B, -1, 3, Attn.num_heads, Attn.head_dim).permute(2, 0, 3, 1, 4)
        _, _, v = qkv_v.unbind(0)
        
        q, k = Attn.q_norm(q), Attn.k_norm(k)

        # print("Attn.fused_attn",Attn.fused_attn)
        # exit(0)
        if Attn.fused_attn:
            x = F.scaled_dot_product_attention(
                q, k, v,
                dropout_p=Attn.attn_drop.p if Attn.training else 0.,
            )
        else:
            q = q * Attn.scale
            attn = q @ k.transpose(-2, -1)
            attn = attn.softmax(dim=-1)
            attn = Attn.attn_drop(attn)
            x = attn @ v

        atten_res=self.my_atten(q,k)
        # print(q.shape, k.shape,atten_res.shape)
        
        x = x.transpose(1, 2).reshape(B, N, C)
        x = Attn.proj(x)
        x = Attn.proj_drop(x)
        return x
    
    
    def forward_block(self, layer, x, prompts):
        Block = self.net.blocks[layer]
        x = x + Block.drop_path1(Block.ls1(self.forward_attn(Block, Block.norm1(x), prompts)))
        x = x + Block.drop_path2(Block.ls2(Block.mlp(Block.norm2(x))))
        return x
        
    
    def forward_vit(self, x, keys, distance):
        # 图(b) Ψ_C：对齐引导的新提示学习前向主干
        net = self.net
        # x = self.net.forward_features(x)
        x = net.patch_embed(x)
        x = net._pos_embed(x)
        x = net.patch_drop(x)
        x = net.norm_pre(x)
        if net.grad_checkpointing and not torch.jit.is_scripting():
            x = checkpoint_seq(net.blocks, x)
        else:
            # x = net.blocks(x)
            for layer, Block in enumerate(self.net.blocks):
                if layer < self.pool.layer:
                    prompts = self.getPrompts(layer, self.pool, keys, distance)
                if prompts is not None:
                    prompts = prompts.to(x.device)
                    x = self.forward_block(layer, x, prompts)
                else:
                    x = x + Block.drop_path1(Block.ls1(Block.attn(Block.norm1(x))))
                    x = x + Block.drop_path2(Block.ls2(Block.mlp(Block.norm2(x))))
        x = self.norm(x)
        z_clf = x[:, 0, :]
        x = self.net.forward_head(x)
        return x, z_clf
    def forward_specific_prompt(self, x, key):
        net = self.net
        # x = self.net.forward_features(x)
        x = net.patch_embed(x)
        x = net._pos_embed(x)
        x = net.patch_drop(x)
        x = net.norm_pre(x)
        if net.grad_checkpointing and not torch.jit.is_scripting():
            x = checkpoint_seq(net.blocks, x)
        else:
            # x = net.blocks(x)
            for layer, Block in enumerate(self.net.blocks):
                if layer in self.layer_e:
                    pTensor = torch.stack(self.pool.prompt_list[layer])
                    prompts=pTensor[key]
                elif layer < self.pool.layer:
                    prompts = self.getPrompts(layer, self.pool, key.unsqueeze(1), None)
                
                if prompts is not None:
                    # print(prompts.shape)
                    prompts = prompts.to(x.device)
                    x = self.forward_block(layer, x, prompts)
                else:
                    x = x + Block.drop_path1(Block.ls1(Block.attn(Block.norm1(x))))
                    x = x + Block.drop_path2(Block.ls2(Block.mlp(Block.norm2(x))))
        x = self.norm(x)
        z_clf = x[:, 0, :]
        x = self.net.forward_head(x)
        return x, z_clf
    def forward_vit_old(self, x, task_id,p_keys_new, keys_new, prompt_list_new):
        with torch.no_grad():
            representations = self.net.forward_features(x)  # [128, 197, 768]
            if self.args.query_pos>=0:
                query = representations[:, self.args.query_pos, :]
            else:
                query = representations[:, 1:, :].mean(dim=1)
        kTensor = torch.stack(self.pool.key_list[0])
        kTensor = kTensor.to(query.device)[:task_id*self.prompt_per_task]   # 已知的key
        
        query=F.normalize(query, dim=1)
        kTensor=F.normalize(kTensor, dim=1)
        p_keys_new=F.normalize(p_keys_new, dim=1)
        
        scores=query @ kTensor.T # similarity
        
        scores_new=torch.matmul(p_keys_new, query.unsqueeze(-1)).squeeze(-1)
        # print(p_keys_new)
        score_w=scores_new.min(-1, keepdim=True)[0]
        # print(score_w)
        
        val, idx = torch.topk(scores, self.topN, dim=1, largest=True)
        
        # print(val, score_w)
        prompt_w=torch.exp((val-score_w).clamp(max=0)/self.args.tau)
        prompt_w_new=torch.ones_like(prompt_w)
        prompt_w=torch.cat((prompt_w_new,prompt_w), dim=1).unsqueeze(-1).unsqueeze(-1)
                               
            
        net = self.net
        # x = self.net.forward_features(x)
        x = net.patch_embed(x)
        x = net._pos_embed(x)
        x = net.patch_drop(x)
        x = net.norm_pre(x)
        
    
        for layer, Block in enumerate(self.net.blocks):
            if layer in self.layer_g:
                prompts = self.getPrompts(layer, self.pool, keys_new, None)
            elif layer in self.layer_e:
                prompts_new= torch.stack(prompt_list_new[layer])[keys_new]
                prompts_old= torch.stack(self.pool.prompt_list[layer])[idx]
                prompts=torch.cat((prompts_new, prompts_old),dim=1)
                
                prompts=(prompts*prompt_w).sum(1)/prompt_w.sum(1)
                
                # prompts = self.getPrompts(layer, self.pool, keys, distance)
            if prompts is not None:
                prompts = prompts.to(x.device)
                x = self.forward_block(layer, x, prompts)
            else:
                x = x + Block.drop_path1(Block.ls1(Block.attn(Block.norm1(x))))
                x = x + Block.drop_path2(Block.ls2(Block.mlp(Block.norm2(x))))
                    
                    
        x = self.norm(x)
        z_clf = x[:, 0, :]
        x = self.net.forward_head(x)
        return x, z_clf

    def forward_stprompt(self, inputs, task_id=None):
        # =========================================================================
        # 第一步：视觉查询提取与提示检索 (Visual Query Extraction & Prompt Retrieval)
        # =========================================================================
        # 图(a) f_R：从输入提取 query（图像特征）
        with torch.no_grad():
            # 1. 视觉查询提取：使用冻结的 ViT 提取全局视觉表征，作为查询向量 q
            # q = Normalize(ViT_frozen(x)[query_pos])
            # 由于 ViT 是冻结的，查询向量 q 免疫于当前任务的标签噪声
            representations = self.net.forward_features(inputs)  # [128, 197, 768]
            # query = representations[:, self.args.query_pos, :]
            if self.args.query_pos>=0:
                query = representations[:, self.args.query_pos, :]
            else:
                query = representations[:, 1:, :].mean(dim=1)
        kTensor = torch.stack(self.pool.key_list[0])
        kTensor = kTensor.to(query.device)
        
        # 图(a) f_G：基于相似度检索/选择 TopK 提示
        if (self.net.training == False or self.args.prompt_comp):
            # 2. 提示检索 (RKM)：计算 q 与池中所有 Key 的余弦相似度 S(q, k_j) = q^T k_j
            # 选取相似度最高的 Top-K 个 Prompt 索引，构成集合 I(x)
            distance, keys = self.similarity(self.pool,query,kTensor,self.topN,task_id)
        else:
            keys = torch.tensor(task_id,requires_grad=False,device=self.device).unsqueeze(0).repeat(embedding.shape[0],1)
            q = nn.functional.normalize(query,dim=-1)
            k = nn.functional.normalize(kTensor,dim=-1)
            distance = 1-torch.matmul(q,k.T)[:,task_id].unsqueeze(1)
        # 图(b) Ψ_C：将已选提示注入 ViT 完成新域学习
        self.solve_selected_prompt(keys)
        logits, z_clf = self.forward_vit(inputs, keys, distance)
       
        
        # print("cross domain prompt sampling rate",res.sum().item()/len(res))
        return logits, distance , z_clf, keys, query

    # ! util functions for compatibility with other experiment pipeline
    def forward_model(self, x: torch.Tensor, task_id=None):
        if task_id is None and not self.net.training:
            # When evaluating with old_model, we don't know the exact task_id.
            # To avoid "selected index k out of range" in similarity() when getting topK from masked dist,
            # we can pass task_id=self.args.prompt_per_task - 1 or something, but actually
            # if task_id is None, similarity will not apply the mask.
            # Let's pass task_id=None which skips the mask logic in similarity.
            pass
        logits, distance, z_clf, keys, query = self.forward_stprompt(x, task_id)
        return logits, keys
        
    def observe(self, inputs, labels,dataset,t):
        #f_T：新提示训练（分类损失 + 提示约束）
        with autocast():
            logits, distance, z_clf, keys, query = self.forward_stprompt(inputs,t)
            
            # =========================================================================
            # Synergistic Knowledge Transmission (SKT)
            # =========================================================================
            
            # --- Ablation Study Controls ---
            # You can control ablation variants via command line args:
            # 1. No PKCI: --lambda_pkci=0.0
            # 2. No SKT: --disable_skt
            # -------------------------------
            
            disable_skt = getattr(self.args, 'disable_skt', False)
            
            if t > 0 and self.old_model is not None and not disable_skt:
                # 1. 使用旧域模型生成伪标签
                with torch.no_grad():
                    # We must pass the task_id of the old model to avoid out of range
                    # The old model has seen tasks 0 to t-1, so task_id=t-1 is the latest valid one for it
                    logits_old, _ = self.old_model.forward_model(inputs, task_id=t-1)
                    pseudo_labels = logits_old.argmax(dim=1)
                
                # 2. 判断伪标签与实际标签的一致性
                match_mask = (pseudo_labels == labels) # [B]
                
                # 初始化总分类 Loss
                loss_cls = torch.zeros(inputs.size(0), device=self.device)
                
                # (a) 对于一致的样本 (伪标签 == 实际标签)
                if match_mask.any():
                    # 还原余弦相似度
                    sim = 1.0 - distance # [B, topN]
                    
                    # Sigmoid 归一化: 1 / (exp(-sim) + 1) -> torch.sigmoid(sim)
                    weights = torch.sigmoid(sim) # [B, topN]
                    
                    # 求均值得到综合平均权重 gamma
                    gamma = weights.mean(dim=-1) # [B]
                    
                    # 动态软化标签融合
                    num_classes = logits.shape[1]
                    '''
                    Y_old = F.softmax(logits_old, dim=1) # [B, C] 旧模型软标签
                    U = torch.full_like(Y_old, 1.0 / logits.shape[1]) # [B, C] uniform
                    gamma_expanded = gamma.unsqueeze(1) # [B, 1]
                    Y_soft = gamma_expanded * Y_old + (1.0 - gamma_expanded) * U # [B, C]
                    '''
                    Y_hard = F.one_hot(labels, num_classes=num_classes).float() # [B, C]
                    U = torch.full_like(Y_hard, 1.0 / num_classes) # [B, C]
                    
                    gamma_expanded = gamma.unsqueeze(1) # [B, 1]
                    Y_soft = gamma_expanded * Y_hard + (1.0 - gamma_expanded) * U # [B, C]
                    
                    # 软标签 CE Loss
                    log_probs = F.log_softmax(logits, dim=1)
                    loss_soft_ce = -(Y_soft * log_probs).sum(dim=1) # [B]
                    
                    loss_cls = torch.where(match_mask, loss_soft_ce, loss_cls)
                
                # (b) 对于不一致的样本 (伪标签 != 实际标签)，走原来的 AGCEloss
                mismatch_mask = ~match_mask
                if mismatch_mask.any():
                    probs = F.softmax(logits, dim=1)
                    probs = torch.clamp(probs, min=1e-7, max=1.0)
                    P_y = probs.gather(1, labels.unsqueeze(1)).squeeze(1)
                    loss_agce = (1.0 - torch.pow(P_y, getattr(self.args, 'agce_q', 0.55))) / getattr(self.args, 'agce_q', 0.55)
                    
                    loss_cls = torch.where(mismatch_mask, loss_agce, loss_cls)
                
                loss_cls = loss_cls.mean()
            else:
                # 第一个任务，直接使用原 AGCELoss
                loss_cls = self.loss(logits, labels)
            
            # 分类损失 + 提示约束损失
            loss_pw = self.args.pw * torch.mean(torch.sum(distance,dim=1))
            loss = loss_cls + loss_pw
            
            # 原型对比损失 (PKCI)
            prompt_keys = torch.stack(self.pool.key_list[0]).to(query.device)
            tau_pkci = getattr(self.args, 'tau_pkci', 0.07)
            loss_pkci = prompt_knowledge_contrastive_isolator_loss(query, prompt_keys, keys, tau=tau_pkci)
            
            # 融合 PKCI，使用可调的 lambda_pkci 作为权重（默认0.1）
            lambda_pkci = getattr(self.args, 'lambda_pkci', 0.1)
            loss = loss + lambda_pkci * loss_pkci
            
            if t>0 and self.args.aux_weight>0:                
                # 图(b) f_A：历史提示在线对齐（旧知识对齐辅助项）
                # loss=loss+self.loss(logits_old, labels)*0.1
                p_keys_new=torch.stack(self.pool.key_list[0])[keys]
                logits_old, z_clf_old= self.old_model.forward_vit_old(inputs, t, p_keys_new, keys, self.pool.prompt_list)
                # logits_old=self.net.forward_head(z_clf_old.unsqueeze(1))
                loss=loss+self.loss(logits_old, labels)*self.args.aux_weight
            self.opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(self.opt)
            scaler.update()
            
            # self.scheduler.step()
        return loss.item()

    def cal_g_change(self):
        with torch.no_grad():
            d = 0
            for i in range(2):
                d += torch.sum((self.g_before[i] - self.general_prompt[i]) ** 2)
            d = torch.sqrt(d)
            d = d.item()
            self.cnt += 1
            self.g_before[0] = self.general_prompt[0].clone()
            self.g_before[1] = self.general_prompt[1].clone()
            self.g_change += d
            self.average_g_change = self.g_change / self.cnt
            h = self.args.adapt_h
            self.gamma = 1 - math.exp(d / (self.average_g_change+1e-5) - h)

    def update_ema_g(self):
        if self.ema_g_flag:
            self.general_prompt_ema = copy.deepcopy(self.general_prompt)
            self.ema_g_flag = False
        else:
            for i in range(12):
                new_average = (1.0 - self.decay) * self.general_prompt[i].data + \
                                self.decay * self.general_prompt_ema[i]
                self.general_prompt_ema[i] = new_average.clone()

    def ema_before_eval(self, t, w=0.5):
        if self.args.use_ema:
            for i in range(12):
                self.backup[i] = self.general_prompt[i].data
                self.general_prompt[i].data = self.general_prompt_ema[i]
        if self.args.use_ema_c:
            self.ema_c.apply_shadow(w)
    
    def ema_after_eval(self):
        if self.args.use_ema:
            for i in range(12):
                self.general_prompt[i].data = self.backup[i]
        if self.args.use_ema_c:
            self.ema_c.restore()
    
    # save the selected prompts
    def solve_selected_prompt(self, keys):
        keys_c = keys.cpu()
        for key in keys_c:
            if self.net.training is True:
                self.prompt_selected_train.append(key)
                self.prompt_selected_sum_train[key] += 1
            elif self.net.training is False:
                self.prompt_selected_test.append(key)
                self.prompt_selected_sum_test[key] += 1
    
    def save_selected_prompt_to_file(self):
        path = os.path.join(self.args.output_path, self.args.info)
        if not os.path.exists(path):
            os.makedirs(path)
        path = os.path.join(path, 'selected_prompts.txt')
        with open(path,'w',encoding='utf-8') as f:
            f.write("sum:\n")
            f.write("train:\n")
            for i, item in enumerate(self.prompt_selected_sum_train):
                f.write(str(item))
                if i % 10 == 9:
                    f.write("\n")
                else:
                    f.write("\t")
            f.write("\ntest\n")
            for i, item in enumerate(self.prompt_selected_sum_test):
                f.write(str(item))
                if i % 10 == 9:
                    f.write("\n")
                else:
                    f.write("\t")
            f.write("\n\nall\ntrain:\n")
            for i, item in enumerate(self.prompt_selected_train):
                f.write(str(item.tolist()))
                if i % 10 == 9:
                    f.write("\n")
                else:
                    f.write("\t")
            f.write("\n\n\n\ntest:\n")
            for i, item in enumerate(self.prompt_selected_test):
                f.write(str(item.tolist()))
                if i % 10 == 9:
                    f.write("\n")
                else:
                    f.write("\t")


    def save_ema_to_file(self, task_id=None):
        if self.args.use_ema_c:
            path = os.path.join(self.args.output_path, self.args.info, 'ema_c')
            if not os.path.exists(path):
                os.makedirs(path)
            path_ema_c = os.path.join(path, str(task_id)+'_ema_c.pkl')
            with open(path_ema_c, 'wb') as f:
                pickle.dump(self.ema_c.shadow, f)
        if self.args.use_ema:
            path = os.path.join(self.args.output_path, self.args.info, 'ema_g')
            if not os.path.exists(path):
                os.makedirs(path)
            path_ema_g = os.path.join(path, str(task_id)+'_ema_g.pkl')
            with open(path_ema_g, 'wb') as f:
                pickle.dump(self.general_prompt_ema, f)

    def load_ema_from_file(self, task_id=None):
        if self.args.use_ema_c:
            path = os.path.join(self.args.output_path, self.args.info, 'ema_c')
            if not os.path.exists(path):
                os.makedirs(path)
            path_ema_c = os.path.join(path, str(task_id)+'_ema_c.pkl')
            with open(path_ema_c, 'rb') as f:
                self.ema_c.shadow = pickle.load(f)
            print("Sucess load the ema_c from: ", path_ema_c)
            
        if self.args.use_ema:
            path = os.path.join(self.args.output_path, self.args.info, 'ema_g')
            if not os.path.exists(path):
                os.makedirs(path)
            path_ema_g = os.path.join(path, str(task_id)+'_ema_g.pkl')
            with open(path_ema_g, 'rb') as f:
                self.general_prompt_ema = pickle.dump(f)
        # if self.args.use_gpu:
        #     self.general_prompt.to('cuda')
        

    def save_prompt_to_file(self, task_id=None):
        path = os.path.join(self.args.output_path, self.args.info, 'prompt_pool')
        if not os.path.exists(path):
            os.makedirs(path)
        path_pool = os.path.join(path, str(task_id)+'_prompt_pool.pkl')
        self.pool.retainPool(path_pool)
        # save the prompt pool
        path = os.path.join(self.args.output_path, self.args.info, 'g_prompt')
        if not os.path.exists(path):
            os.makedirs(path)
        path_g_prompt = os.path.join(path, str(task_id)+'_g_prompt.pt')
        torch.save(self.general_prompt, path_g_prompt)

    def load_prompt_from_file(self, task_id=None):
        path = os.path.join(self.args.output_path, self.args.info, 'prompt_pool')
        if not os.path.exists(path):
            os.makedirs(path)
        path_pool = os.path.join(path, str(task_id)+'_prompt_pool.pkl')
        self.pool.loadPool(path_pool, update_key=True, update_prompt=True, device='cuda')
        # load general prompt
        path = os.path.join(self.args.output_path, self.args.info, 'g_prompt')
        path_g_prompt = os.path.join(path, str(task_id)+'_g_prompt.pt')
        self.general_prompt = torch.load(path_g_prompt)
        # if self.args.use_gpu:
        #     self.general_prompt.to('cuda')
        print("Sucess load the prompt pool from: ", path_pool)
        print("Sucess load the g prompt from: ", path_g_prompt)
    
    def save_model_to_file(self, task_id=None):
        path = os.path.join(self.args.output_path, self.args.info, 'model')
        if not os.path.exists(path):
            os.makedirs(path)
        path_model = os.path.join(path, str(task_id)+'model.pt')
        torch.save(self.state_dict(), path_model)

    def load_model_from_file(self, task_id=None):
        path = os.path.join(self.args.output_path, self.args.info, 'model')
        if not os.path.exists(path):
            os.makedirs(path)
        path_model = os.path.join(path, str(task_id)+'model.pt')
        self.load_state_dict(torch.load(path_model), strict=False)
        print("Sucess load the model from ", path_model)

    def set_g_prompt_not_update(self):
        for i in self.general_prompt:
            i.requires_grad = False
    
   
