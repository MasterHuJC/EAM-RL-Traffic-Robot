import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from collections import deque
import random
import os
from .networks import DuelingQNetwork, PerceptionNetwork, QNetwork, MLPPerceptionNetwork

class EAMAgent:
    def __init__(self, state_dim: int, action_dim: int, config: dict):
        assert action_dim == 12, f"Action dim must be 12, got {action_dim}"
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # 感知网络
        from .networks import DuelingQNetwork, PerceptionNetwork, QNetwork, MLPPerceptionNetwork, GCNPerceptionNetwork,StateFusion, NoisyLinear

        # 感知网络
        if config.get('perception_type', 'gat') == 'gat':
            self.perception_network = PerceptionNetwork(
                input_dim=config['node_feature_dim'],
                hidden_dim=config.get('perception_hidden_dim', 128),
                output_dim=config['perception_output_dim']
            ).to(self.device)
        elif config['perception_type'] == 'mlp':
            self.perception_network = MLPPerceptionNetwork(
                input_dim=config['node_feature_dim'],
                hidden_dim=config.get('perception_hidden_dim', 128),
                output_dim=config['perception_output_dim']
            ).to(self.device)
        elif config['perception_type'] == 'gcn':
            self.perception_network = GCNPerceptionNetwork(
                input_dim=config['node_feature_dim'],
                hidden_dim=config.get('perception_hidden_dim', 128),
                output_dim=config['perception_output_dim']
            ).to(self.device)
        else:
            raise ValueError(f"Unknown perception_type: {config['perception_type']}")

        # 门控融合开关
        self.use_gating = config.get('use_gating', True)
        if self.use_gating:
            self.fusion = StateFusion(
                gcn_dim=config.get('gcn_dim', 128),
                global_dim=config.get('global_dim', 128),
                out_dim=config['perception_output_dim'],
            ).to(self.device)

        # Q网络
        use_noisynet = config.get('use_noisynet', True)
        # Q网络
        if config.get('use_dueling', True):
            self.q_network = DuelingQNetwork(
                input_dim=config['perception_output_dim'],
                action_dim=action_dim
            ).to(self.device)
            if not use_noisynet:
                # 替换掉 DuelingQNetwork 里的 NoisyLinear
                self.q_network.advantage = nn.Linear(self.q_network.advantage.in_features, self.q_network.advantage.out_features).to(self.device)
            self.target_q_network = DuelingQNetwork(
                input_dim=config['perception_output_dim'],
                action_dim=action_dim
            ).to(self.device)
            if not use_noisynet:
                self.target_q_network.advantage = nn.Linear(self.target_q_network.advantage.in_features, self.target_q_network.advantage.out_features).to(self.device)
        else:
            self.q_network = QNetwork(config['perception_output_dim'], action_dim).to(self.device)
            self.target_q_network = QNetwork(config['perception_output_dim'], action_dim).to(self.device)

        self.target_q_network.load_state_dict(self.q_network.state_dict())

        # 优化器
        self.optimizer = optim.AdamW(
            list(self.q_network.parameters()) + list(self.perception_network.parameters()),
            lr=config.get('learning_rate', 1e-4),  # 降低学习率
            weight_decay=config.get('weight_decay', 1e-4)
        )

        # Replay buffer
        self.memory = deque(maxlen=config.get('memory_capacity', 50000))  # 减小缓冲区

        # 探索参数
        self.epsilon = config.get('epsilon_start', 1.0)
        self.epsilon_end = config.get('epsilon_end', 0.2)  # 提高最终探索率
        self.epsilon_decay = config.get('epsilon_decay', 0.97)  # 更快的衰减
        self.noise_scale = config.get('noise_scale', 0.5)  # 增加噪声强度
        self.noise_decay = config.get('noise_decay', 0.99)  # 更快的噪声衰减

        # 学习参数
        self.gamma = config.get('gamma', 0.99)
        self.batch_size = config.get('batch_size', 128)  # 减小批量大小
        self.target_update = config.get('target_update', 200)  # 更频繁的目标网络更新
        self.tau = config.get('tau', 0.01)
        self.entropy_coef = config.get('entropy_coef', 0.1)  # 增加熵正则化
        self.update_count = 0
        self.steps_done = 0
        self.epsilon_strategy = config.get('epsilon_strategy', 'exponential')

        # 奖励归一化
        self.reward_mean = 0.0
        self.reward_std = 1.0
        self.reward_count = 0
        self.reward_m2 = 0.0

        # 用于策略熵计算的缓存
        self.last_state = None
        self.last_edge_index = None
        self.last_edge_attr = None

    def act(self, state, edge_index, edge_attr=None, training=True, return_q=False):
        # 保存状态用于策略熵计算
        self.last_state = state
        self.last_edge_index = edge_index
        self.last_edge_attr = edge_attr
        
        if state is None or edge_index is None:
            if return_q:
                return random.randrange(self.action_dim), np.zeros(self.action_dim)
            else:
                return random.randrange(self.action_dim)

        emb = self._encode_state(state, edge_index, edge_attr)

        with torch.no_grad():
            q_values = self.q_network(emb.unsqueeze(0)).squeeze(0).cpu().numpy()

        # 改进的探索策略 - 基于熵的动态探索
        current_entropy = self.get_policy_entropy()
        exploration_bonus = max(0, (50 - self.steps_done) / 50)  # 随时间减少探索
        dynamic_epsilon = self.epsilon * (1.0 + exploration_bonus)
        
        if training and np.random.rand() < dynamic_epsilon:
            # 在前半段训练更多探索
            if self.steps_done < 1000 or np.random.rand() < 0.3:
                action = random.randrange(self.action_dim)
            else:
                noise = self.noise_scale * np.random.randn(self.action_dim)
                action = np.argmax(q_values + noise)
        else:
            action = np.argmax(q_values)

        if return_q:
            return action, q_values
        else:
            return action

    def remember(self, state, edge_index, edge_attr, action, reward, next_state, next_edge_index, next_edge_attr, done):
        self._update_reward_stats(reward)
        norm_r = (reward - self.reward_mean) / (self.reward_std + 1e-6)
        self.memory.append((state, edge_index, edge_attr, action, norm_r, next_state, next_edge_index, next_edge_attr, done))

    def learn(self):
        if len(self.memory) < self.batch_size * 2:  # 需要更多样本
            return None

        batch = random.sample(self.memory, self.batch_size)
        states, edges, edge_attrs, actions, rewards, next_states, next_edges, next_edge_attrs, dones = zip(*batch)

        s_emb = torch.stack([
            self._encode_state(s, e, ea)
            for s, e, ea in zip(states, edges, edge_attrs)
        ])
        ns_emb = torch.stack([
            self._encode_state(s, e, ea)
            for s, e, ea in zip(next_states, next_edges, next_edge_attrs)
        ])

        a = torch.tensor(actions, dtype=torch.long, device=self.device).unsqueeze(1)
        r = torch.tensor(rewards, dtype=torch.float, device=self.device).unsqueeze(1)
        d = torch.tensor(dones, dtype=torch.float, device=self.device).unsqueeze(1)

        q_val = self.q_network(s_emb).gather(1, a)
        with torch.no_grad():
            next_actions = self.q_network(ns_emb).argmax(dim=1, keepdim=True)
            q_next = self.target_q_network(ns_emb).gather(1, next_actions)
            q_target = r + (1 - d) * self.gamma * q_next

        # Q值裁剪，防止过度估计
        q_target = torch.clamp(q_target, -5, 20)

        loss = F.smooth_l1_loss(q_val, q_target)

        # 熵正则项
        policy = F.softmax(self.q_network(s_emb), dim=1)
        logp = F.log_softmax(self.q_network(s_emb), dim=1)
        entropy = -(policy * logp).sum(dim=1).mean()
        loss -= self.entropy_coef * entropy

        self.optimizer.zero_grad()
        loss.backward()
        
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(self.q_network.parameters(), 0.5)
        torch.nn.utils.clip_grad_norm_(self.perception_network.parameters(), 0.5)
        
        self.optimizer.step()

        # 学习率衰减
        if self.update_count % 100 == 0:
            for param_group in self.optimizer.param_groups:
                param_group['lr'] *= 0.99

        self.update_count += 1
        self.steps_done += 1
        self.noise_scale = max(0.1, self.noise_scale * self.noise_decay)

        # 更新目标网络
        if self.update_count % self.target_update == 0:
            for tp, p in zip(self.target_q_network.parameters(), self.q_network.parameters()):
                tp.data.copy_(self.tau * p.data + (1 - self.tau) * tp.data)

        return loss.item()

    def get_policy_entropy(self):
        """计算当前策略的熵"""
        if self.last_state is None or self.last_edge_index is None:
            return 0
        
        self.q_network.eval()
        with torch.no_grad():
            emb = self._encode_state(self.last_state, self.last_edge_index, self.last_edge_attr)
            q_values = self.q_network(emb.unsqueeze(0))
            probabilities = F.softmax(q_values / max(0.1, self.epsilon), dim=1)
            entropy = -(probabilities * torch.log(probabilities + 1e-9)).sum().item()
        
        return entropy

    def _update_reward_stats(self, reward: float):
        self.reward_count += 1
        delta = reward - self.reward_mean
        self.reward_mean += delta / self.reward_count
        delta2 = reward - self.reward_mean
        self.reward_m2 += delta * delta2
        self.reward_std = (self.reward_m2 / self.reward_count) ** 0.5

    def _encode_state(self, state, edge_index, edge_attr=None):
        if state is None or edge_index is None:
            return torch.zeros(self.config['perception_output_dim'], device=self.device)

        x = state.to(self.device)
        ei = edge_index.to(self.device)
        ea = edge_attr.to(self.device) if edge_attr is not None else None

        batch = torch.zeros(x.size(0), dtype=torch.long, device=self.device)
        emb = self.perception_network(x, ei, ea, batch=batch)
        return emb.squeeze(0) if emb.dim() == 2 and emb.size(0) == 1 else emb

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