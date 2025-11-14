import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from collections import deque
import random
import os
from .networks import DuelingQNetwork, PerceptionNetwork
from torchrl.data import PrioritizedReplayBuffer

class EAMAgent:
    def __init__(self, state_dim: int, action_dim: int, config: dict):
        assert action_dim == 4, f"Action dim must be 4, got {action_dim}"
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # 网络初始化
        self.perception_network = PerceptionNetwork(
            input_dim=config['node_feature_dim'],
            hidden_dim=config.get('perception_hidden_dim', 128),
            output_dim=config['perception_output_dim']
        ).to(self.device)

        self.q_network = DuelingQNetwork(config['perception_output_dim'], action_dim).to(self.device)
        self.target_q_network = DuelingQNetwork(config['perception_output_dim'], action_dim).to(self.device)
        self.target_q_network.load_state_dict(self.q_network.state_dict())

        # 优化器与学习率调度器
        self.optimizer = optim.AdamW(
            list(self.q_network.parameters()) + list(self.perception_network.parameters()),
            lr=config.get('learning_rate', 1e-3),
            weight_decay=config.get('weight_decay', 1e-4)
        )
        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=config.get('lr_step', 100),
            gamma=config.get('lr_gamma', 0.9)
        )

        # 经验回放
        self.memory = deque(maxlen=config.get('memory_capacity', 10000))

        # 奖励归一化统计
        self.reward_mean = 0.0
        self.reward_std = 1.0
        self.reward_count = 0
        self.reward_m2 = 0.0

        # 探索参数
        self.epsilon = config.get('epsilon_start', 1.0)
        self.epsilon_end = config.get('epsilon_end', 0.05)
        self.epsilon_decay = config.get('epsilon_decay', 0.995)
        self.noise_scale = config.get('noise_scale', 0.3)

        # 超参数
        self.gamma = config.get('gamma', 0.99)
        self.batch_size = config.get('batch_size', 64)
        self.target_update = config.get('target_update', 100)
        self.tau = config.get('tau', 0.01)
        self.update_count = 0

        self.entropy_coef = config.get('entropy_coef', 0.01)

        # 行为克隆模块（可选）
        self.imitation_learner = None
        self.epsilon_strategy = config.get('epsilon_strategy', 'exponential')  # 'linear' 或 'exponential'
        self.epsilon_decay_steps = config.get('epsilon_decay_steps', 100000)   # 线性衰减总步数
        self.steps_done = 0  # 新增：记录总步数
        self.noise_decay = config.get('noise_decay', 0.999)  # 噪声衰减系数

    def act(self, state, edge_index, training=True) -> int:
        if state is None or edge_index is None:
            return random.randrange(self.action_dim)

        emb = self._encode_state(state, edge_index)

        if training and (np.random.rand() < self.epsilon or np.random.rand() < 0.05):  # 额外 5% 随机探索
            if np.random.rand() < 0.3:  # 30% 纯随机动作
                return random.randrange(self.action_dim)
            else:  # 70% 带噪声的Q值探索
                with torch.no_grad():
                    q = self.q_network(emb.unsqueeze(0))
                    noise = self.noise_scale * torch.randn_like(q)
                    noisy_q = q + noise
                    return int(noisy_q.argmax().item())
        else:
            with torch.no_grad():
                q = self.q_network(emb.unsqueeze(0)).squeeze(0)
                return int(q.argmax().item())

        self.memory = PrioritizedReplayBuffer(
            max_size=config.get('memory_capacity', 10000),
            alpha=0.6,  # 控制优先级权重
            beta=0.4    # 控制重要性采样
        )

    def _update_reward_stats(self, reward: float):
        self.reward_count += 1
        delta = reward - self.reward_mean
        self.reward_mean += delta / self.reward_count
        delta2 = reward - self.reward_mean
        self.reward_m2 += delta * delta2
        self.reward_std = (self.reward_m2 / self.reward_count) ** 0.5

    def learn(self):
        if len(self.memory) < self.batch_size:
            return None

        batch = random.sample(self.memory, self.batch_size)
        states, edges, actions, rewards, next_states, next_edges, dones = self.new_method(batch)

        s_emb = torch.stack([self._encode_state(s, e) for s, e in zip(states, edges)])
        ns_emb = torch.stack([self._encode_state(s, e) for s, e in zip(next_states, next_edges)])

        a = torch.tensor(actions, dtype=torch.long, device=self.device).unsqueeze(1)
        r = torch.tensor(rewards, dtype=torch.float, device=self.device).unsqueeze(1)
        d = torch.tensor(dones, dtype=torch.float, device=self.device).unsqueeze(1)

        q_val = self.q_network(s_emb).gather(1, a)

        with torch.no_grad():
            next_actions = self.q_network(ns_emb).argmax(dim=1, keepdim=True)  # 用当前网络选动作
            q_next = self.target_q_network(ns_emb).gather(1, next_actions)      # 用目标网络估值
            q_target = r + (1 - d) * self.gamma * q_next

        loss = F.smooth_l1_loss(q_val, q_target)

        # 增加熵正则项提升策略多样性
        policy = F.softmax(self.q_network(s_emb), dim=1)
        logp = F.log_softmax(self.q_network(s_emb), dim=1)
        entropy = -(policy * logp).sum(dim=1).mean()
        loss -= self.entropy_coef * entropy

        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_network.parameters(), 1.0)
        nn.utils.clip_grad_norm_(self.perception_network.parameters(), 1.0)
        self.optimizer.step()
        self.scheduler.step()

        self.update_count += 1
        if self.update_count % self.target_update == 0:
            for tp, p in zip(self.target_q_network.parameters(), self.q_network.parameters()):
                tp.data.copy_(self.tau * p.data + (1 - self.tau) * tp.data)

        self.noise_scale = max(0.1, self.noise_scale * self.noise_decay)  # 噪声不低于 0.1
        self.update_count += 1
        self.steps_done += 1  # 记录总步数

        # 更新 epsilon（支持线性和指数衰减）
        if self.epsilon_strategy == 'exponential':
            self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        elif self.epsilon_strategy == 'linear':
            decay_rate = (self.config['epsilon_start'] - self.epsilon_end) / self.epsilon_decay_steps
            self.epsilon = max(self.epsilon_end, self.config['epsilon_start'] - decay_rate * self.steps_done)
        else:
            raise ValueError(f"Unknown epsilon strategy: {self.epsilon_strategy}")

        return loss.item()

    def new_method(self, batch):
        states, edges, actions, rewards, next_states, next_edges, dones = zip(*batch)
        return states,edges,actions,rewards,next_states,next_edges,dones

    def _encode_state(self, state, edge_index):
        if state is None or edge_index is None:
            return torch.zeros(self.config['perception_output_dim'], device=self.device)

        x = state.to(self.device)
        ei = edge_index.to(self.device)
        batch = torch.zeros(x.size(0), dtype=torch.long, device=self.device)
        emb = self.perception_network(x, ei, batch)
        if emb.dim() == 2 and emb.size(0) == 1:
            return emb.squeeze(0)
        return emb

    def save(self, path: str):
        torch.save({
            'perception': self.perception_network.state_dict(),
            'q_network': self.q_network.state_dict(),
            'target_q_network': self.target_q_network.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon
        }, path)

    def load(self, path: str):
        checkpoint = torch.load(path, map_location=self.device)
        self.perception_network.load_state_dict(checkpoint['perception'])
        self.q_network.load_state_dict(checkpoint['q_network'])
        self.target_q_network.load_state_dict(checkpoint['target_q_network'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.epsilon = checkpoint.get('epsilon', self.epsilon)
