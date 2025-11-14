import random
import numpy as np

class FTCAgent:
    def __init__(self, action_dim: int, mode: str = "fixed", fixed_action: int = 0):
        """
        mode: "fixed" 固定动作, "cycle" 轮流动作, "random" 随机动作
        fixed_action: 固定输出的动作编号
        """
        self.action_dim = action_dim
        self.mode = mode
        self.fixed_action = fixed_action
        self.counter = 0
        self.epsilon = 0.0
        
    def act(self, state, edge_index=None, edge_attr=None, training=True, return_q=False):
        if self.mode == "fixed":
            action = self.fixed_action
        elif self.mode == "cycle":
            action = self.counter % self.action_dim
            self.counter += 1
        elif self.mode == "random":
            action = random.randint(0, self.action_dim - 1)
        else:
            action = self.fixed_action
            
        if return_q:
            # 为FTCAgent返回一个固定的Q值分布
            q_values = np.zeros(self.action_dim)
            q_values[action] = 1.0  # 选择动作的Q值为1，其余为0
            return action, q_values
        else:
            return action

    def remember(self, *args, **kwargs):
        pass

    def learn(self):
        pass
        
    def get_policy_entropy(self):
        """FTCAgent的策略熵计算"""
        if self.mode == "fixed":
            return 0  # 固定策略，熵为0
        elif self.mode == "cycle":
            # 循环策略，熵为log(action_dim)
            return np.log(self.action_dim)
        elif self.mode == "random":
            # 随机策略，熵最大
            return np.log(self.action_dim)
        else:
            return 0