# Python标准库
import pickle
import copy
import io

# 第三方库
import torch
import torch.nn as nn

# 注释掉的导入
# import torch_scatter as ts
# import transformers

# transformers.logging.set_verbosity(50)


class PromptPool():
  """
  提示池管理类
  用于管理组件提示的存储和检索，包含知识对齐机制
  
  该类实现了一个分层的提示池系统，每层包含多个key-prompt对，支持提示的初始化、加载、保存和频率记录等功能
  """
  def __init__(self):
    """
    初始化提示池的基本属性
    """
    self.total = None  # 每一层提示池中的key总数
    self.new = None    # 每一层新添加的key数量
    self.pnum = None   # 每个key对应的prompt数量
    self.pdim = None   # prompt的维度
    self.kdim = None   # key的维度
    self.key_list = None     # 存储key的列表，形状为(layer, total, kdim)
    self.prompt_list = None  # 存储prompt的列表，形状为(layer, total, pnum, pdim)
    self.layer = None  # prompt池的层数
    self.taskID_dict = {}  # 任务ID字典，记录每个任务对应的key总数
    self.key_freq_past = None  # 过去的key使用频率，用于频率感知的提示选择
    self.key_freq_now = None   # 当前的key使用频率，用于记录当前训练轮次的使用情况
    
  # ! support uniform init (jax default => U(0, 0.01))
  def initPool(self,layer,total,pnum,pdim,kdim,device,embedding_layer=None,init_type='default'):
    """
    根据指定的init_type初始化提示池和键
    
    参数:
        layer (int): prompt池的层数
        total (int): 每层提示池中的key数量
        pnum (int): 每个key对应的prompt数量
        pdim (int): prompt维度
        kdim (int): key维度
        device (str): 计算设备
        embedding_layer (nn.Embedding, optional): 预训练词嵌入，用于词嵌入初始化
        init_type (str, optional): 初始化类型 ('default', 'unif')
    """
    # layer = 12
    self.layer = layer
    # ! pool size per layer. if dual prompt : entire pool size = task num
    self.total = total # 每一层提示池中的key数量
    self.new = 0
    # ! equal to 'expert prompt length' in dual prompt paper
    self.pnum = pnum  # 每个key对应的prompt数量
    self.pdim = pdim  # prompt维度
    self.kdim = kdim  # key维度
    self.key_freq_past = torch.ones(total,requires_grad=False,device=device)  # 过去的key使用频率
    self.key_freq_now = torch.ones(total,requires_grad=False,device=device)  # 当前的key使用频率
    self.init_type = init_type  # 初始化类型

    # 使用词嵌入初始化key
    if embedding_layer != None:
      embedding_layer.to(device)
      self.key_list = []
      for i in range(self.layer):
        layer_pool = []

        for j in range(total):
          words = torch.randint(low=500,high=10000,size=(1,1),device=device)
          key = embedding_layer(words).squeeze().clone().detach()
          layer_pool.append(key.requires_grad_(True))

        self.key_list.append(layer_pool)
      
    else:
      self.key_list = []
      for i in range(self.layer):
        if self.init_type == 'default':
          self.key_list.append([torch.randn(kdim,requires_grad=True,device=device) for j in range(total)])
        elif self.init_type == 'unif':  # ! same with l2p initialization
          self.key_list.append([nn.init.uniform_(torch.randn(kdim,requires_grad=True,device=device)) for j in range(total)])
          # self.key_list.append([torch.tensor(0.01*torch.rand(kdim),requires_grad=True,device=device) for j in range(total)])
        else:
          raise ValueError('not supported init type')

    # 使用词嵌入初始化prompt
    if embedding_layer != None:
      embedding_layer.to(device)
      self.prompt_list = []
      for i in range(self.layer):
        layer_pool = []

        for j in range(total):
          words = torch.randint(low=500,high=10000,size=(1,pnum),device=device)
          prompts = embedding_layer(words).squeeze().clone().detach()
          layer_pool.append(prompts.requires_grad_(True))
        self.prompt_list.append(layer_pool)
    
    else:
      self.prompt_list = []
      for i in range(self.layer):
        if self.init_type == 'default':
          self.prompt_list.append([torch.randn((pnum,pdim),requires_grad=True,device=device) for j in range(total)])
        elif self.init_type == 'unif':  # ! same with l2p initialization
          self.prompt_list.append([nn.init.uniform_(torch.randn((pnum,pdim),requires_grad=True,device=device), -1, 1) for j in range(total)])
          # self.prompt_list.append([torch.tensor(0.01*torch.rand((pnum,pdim)),requires_grad=True,device=device) for j in range(total)])
        else:
          raise ValueError('not supported init type')
    
    # 更新任务ID字典
    self.taskID_dict[len(self.taskID_dict.keys())] = self.total


  def freezePool(self):
    """
    冻结所有提示参数
    将prompt池中的所有key和prompt的requires_grad设置为False
    """
    for l in range(len(self.key_list)):
      for i in range(len(self.key_list[l])):
        self.key_list[l][i] = self.key_list[l][i].clone().detach().requires_grad_(False)
    
    for l in range(len(self.prompt_list)):
      for i in range(len(self.prompt_list[l])):
        self.prompt_list[l][i] = self.prompt_list[l][i].clone().detach().requires_grad_(False)

  def loadPool(self,path=None,update_key=False,update_prompt=False,device='cpu'):
    """
    从指定路径加载提示池数据
    
    参数:
        path (str): 提示池数据的文件路径
        update_key (bool, optional): 是否允许key参数的梯度更新
        update_prompt (bool, optional): 是否允许prompt参数的梯度更新
        device (str, optional): 计算设备
    """
    with open(path,'rb') as f:
      try:
        pool = pickle.load(f)
      except RuntimeError:
        f.seek(0)
        class _CPUUnpickler(pickle.Unpickler):
          def find_class(self, module, name):
            if module == 'torch.storage' and name == '_load_from_bytes':
              return lambda b: torch.load(io.BytesIO(b), map_location='cpu')
            return super().find_class(module, name)
        pool = _CPUUnpickler(f).load()
      self.key_list = pool.key_list
      self.prompt_list = pool.prompt_list
      self.total = pool.total
      self.new = 0
      self.pnum = pool.pnum
      self.pdim = pool.pdim
      self.kdim = pool.kdim
      self.layer = pool.layer

      self.taskID_dict = pool.taskID_dict
    
    for l in range(len(self.key_list)):
      for i in range(len(self.key_list[l])):
        self.key_list[l][i] = self.key_list[l][i].to(device)
        self.key_list[l][i].requires_grad_(update_key)
    
    for l in range(len(self.prompt_list)):
      for i in range(len(self.prompt_list[l])):
        self.prompt_list[l][i] = self.prompt_list[l][i].to(device)
        self.prompt_list[l][i].requires_grad_(update_prompt)
  
  def addPrompt(self,add,device,embedding_layer=None):
    """
    向提示池中添加新的提示参数
    
    参数:
        add (int): 要添加的新key数量
        device (str): 计算设备
        embedding_layer (nn.Embedding, optional): 预训练词嵌入，用于词嵌入初始化
    """
    if add == 0:
      self.taskID_dict[len(self.taskID_dict.keys())] = self.total
      return
    self.total += add  # 更新总key数量
    self.new = add  # 更新新增key数量

    # 使用词嵌入初始化新的key
    if embedding_layer != None:
      self.key_list = []
      for l in range(self.layer):
        ktmp = []

        for i in range(add):
          words = torch.randint(low=500,high=10000,size=(1,1),device=device)
          key = embedding_layer(words).squeeze().clone().detach()
          ktmp.append(key.requires_grad_(True))

        self.key_list[l] = self.key_list[l] + ktmp
    
    else:
      for l in range(len(self.key_list)):
        ktmp = [torch.randn(self.kdim,requires_grad=True,device=device) for i in range(add)]
        self.key_list[l] = self.key_list[l] + ktmp

    # 使用词嵌入初始化新的prompt
    if embedding_layer != None:
      for l in range(len(self.prompt_list)):
        ptmp = []

        for i in range(add):
          words = torch.randint(low=500,high=10000,size=(1,self.pnum),device=device)
          prompts = embedding_layer(words).squeeze().clone().detach()
          ptmp.append(prompts.requires_grad_(True))

        self.prompt_list[l] = self.prompt_list[l] + ptmp

    else:
      for l in range(len(self.prompt_list)):
        ptmp = [torch.randn((self.pnum,self.pdim),requires_grad=True,device=device) for i in range(add)]
        #ptmp = [torch.randn((self.pnum,self.pdim),requires_grad=True,device=device) for i in range(add-1)]+[torch.zeros((self.pnum,self.pdim),requires_grad=False,device=device)]
        self.prompt_list[l] = self.prompt_list[l] + ptmp
      
    # 更新任务ID字典
    self.taskID_dict[len(self.taskID_dict.keys())] = self.total
  
  def retainPool(self, path):
    """
    将提示池保存到指定路径
    
    参数:
        path (str): 保存路径
    """
    tmp_pool = copy.deepcopy(self)
    for l in range(tmp_pool.layer):
      for num in range(tmp_pool.total):
        tmp_pool.key_list[l][num] = tmp_pool.key_list[l][num].detach().to('cpu')
        tmp_pool.prompt_list[l][num] = tmp_pool.prompt_list[l][num].detach().to('cpu')

    with open(path,'wb') as f:
      pickle.dump(tmp_pool,f)
    return
  
  def record_freq(self,selectedKey):
    """
    记录key的使用频率
    
    参数:
        selectedKey (torch.Tensor): 被选择的key的索引
    """
    selectedKey = selectedKey.reshape(-1).tolist()
    for k in selectedKey:
      self.key_freq_now[k] += 1
