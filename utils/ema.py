class EMA_classifier():
    """
    指数移动平均(EMA)分类器，用于在训练过程中维护模型参数的滑动平均
    
    EMA可以平滑模型参数的更新，提高模型的泛化能力和稳定性
    """
    
    def __init__(self, model, decay, args):
        """
        初始化EMA分类器
        
        Args:
            model: 要应用EMA的模型
            decay: EMA衰减率，控制历史参数的权重
            args: 包含训练配置的参数对象
        """
        self.model = model  # 原始模型
        self.decay = decay  # EMA衰减率
        self.shadow = {}  # 存储参数的阴影值（即EMA值）
        self.backup = {}  # 备份原始参数，用于恢复
        self.flag = True  # 标记是否已注册参数
        self.args = args  # 训练配置参数

    def register(self):
        """
        注册模型中需要进行EMA的参数
        
        将模型中所有可训练参数的初始值克隆到shadow字典中
        """
        for name, param in self.model.named_parameters():
            if param.requires_grad:  # 只对可训练参数进行EMA
                self.shadow[name] = param.data.clone()

    def update(self):
        """
        更新EMA参数
        
        对模型的当前参数和历史EMA参数进行加权平均，更新shadow字典
        """
        if self.flag:  # 如果是第一次更新，先注册参数
            self.register()
            self.flag = False
        else:
            for name, param in self.model.named_parameters():
                if param.requires_grad:
                    assert name in self.shadow  # 确保参数已注册
                    
                    # 根据配置选择不同的更新策略
                    if self.args.adapt_ema_c:
                        # 自适应EMA：使用模型的gamma参数作为衰减率
                        new_average = self.model.gamma * self.shadow[name] + (1.0 - self.model.gamma) * param.data 
                    else:
                        # 固定衰减率的EMA
                        new_average = self.decay * self.shadow[name] + (1.0 - self.decay) * param.data 
                    
                    self.shadow[name] = new_average.clone()

    def apply_shadow(self, w=0.5):
        """
        将模型参数替换为EMA阴影参数
        
        Args:
            w (float): 融合权重，用于测试时的参数融合
        """
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.shadow  # 确保参数已注册
                
                self.backup[name] = param.data  # 备份原始参数
                
                # 根据配置选择不同的应用策略
                if self.args.test_fuse_c:
                    # 测试时融合原始参数和EMA参数
                    param.data = self.shadow[name] * w + param.data * (1-w)
                else:
                    # 直接使用EMA参数
                    param.data = self.shadow[name]

    def restore(self):
        """
        恢复模型的原始参数
        
        将模型参数从backup字典中恢复，并根据配置选择是否进行融合
        """
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                assert name in self.backup  # 确保参数已备份
                
                # 根据配置选择不同的恢复策略
                if self.args.train_fuse_c:
                    # 训练时融合原始参数和EMA参数
                    new_average = (self.backup[name] + self.shadow[name]) / 2 
                    param.data = new_average.clone()
                else:
                    # 直接恢复原始参数
                    param.data = self.backup[name]
        
        self.backup = {}  # 清空备份字典