import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, global_mean_pool, global_max_pool, GraphNorm

class PerceptionNetwork(nn.Module):
    """
    增强版图感知网络：
    - 采用GATv2Conv替代GCNConv，支持动态注意力
    - 引入边特征处理
    - 优化残差连接和归一化策略
    """
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_layers: int = 3,
        dropout: float = 0.3,
        heads: int = 4,
        use_ln: bool = True,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.dropout = dropout
        self.heads = heads

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        self.convs.append(GATv2Conv(input_dim, hidden_dim, heads=heads, edge_dim=1))
        self.norms.append(GraphNorm(hidden_dim * heads) if use_ln else nn.Identity())

        for _ in range(1, num_layers - 1):
            self.convs.append(GATv2Conv(hidden_dim * heads, hidden_dim, heads=heads, edge_dim=1))
            self.norms.append(GraphNorm(hidden_dim * heads) if use_ln else nn.Identity())

        self.convs.append(GATv2Conv(hidden_dim * heads, hidden_dim, heads=1, edge_dim=1))
        self.norms.append(GraphNorm(hidden_dim) if use_ln else nn.Identity())

        self.pool = {
            'mean': global_mean_pool,
            'max': global_max_pool,
            'attn': nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.Tanh(),
                nn.Linear(hidden_dim // 2, 1),
                nn.Sigmoid()
            ).to(self.device)  # attn 层放入 device
        }

        self.fc_out = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x, edge_index, edge_attr=None, batch=None):
        # 兼容：如果传入的是 Data 对象或类似 mapping，取出其 .x
        if hasattr(x, "x"):
            x = x.x

        # 若传入的是 storage/mapping 尝试取 .x
        if not isinstance(x, (torch.Tensor, list, tuple)):
            x = getattr(x, "x", x)

        # 设备一致性
        device = next(self.parameters()).device
        if isinstance(x, torch.Tensor):
            x = x.to(device)
        else:
            x = tuple(xx.to(device) if isinstance(xx, torch.Tensor) else xx for xx in x)

        edge_index = edge_index.to(device)
        if edge_attr is not None:
            edge_attr = edge_attr.to(device)

        # 默认边特征
        if edge_attr is None:
            edge_attr = torch.ones(edge_index.size(1), 1, device=device)

        # 基本断言，便于快速定位上游错误
        assert isinstance(x, (torch.Tensor, tuple, list)), f"x must be Tensor or (Tensor, Tensor), got {type(x)}"
        if isinstance(x, torch.Tensor):
            assert x.dim() == 2, f"x should be [N, F], got {x.shape}"
        assert edge_index.dim() == 2 and edge_index.size(0) == 2, f"edge_index must be [2, E], got {edge_index.shape}"
        assert edge_index.size(1) == edge_attr.size(0), f"edge_index: {edge_index.size()}, edge_attr: {edge_attr.size()}"

        # GATv2 层前向
        for i, conv in enumerate(self.convs):
            identity = x if isinstance(x, torch.Tensor) else (x[0] if isinstance(x, (list, tuple)) else x)
            x = conv(x, edge_index, edge_attr)  # conv 接受 Tensor 或 (x_l, x_r)
            x = self.norms[i](x)
            x = F.elu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
            if isinstance(x, torch.Tensor) and x.shape[-1] == identity.shape[-1]:
                x = x + identity

        # batch 兼容
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=device)

        x_mean = self.pool['mean'](x, batch)
        x_max = self.pool['max'](x, batch)

        # 注意力池化（确保形状一致）
        attn_module = self.pool['attn']
        attn_weights = attn_module(x) if hasattr(attn_module, "__call__") else attn_module(x.to(device))
        if attn_weights.dim() == 1:
            attn_weights = attn_weights.view(-1, 1)
        x_attn = x * attn_weights
        x_attn = global_mean_pool(x_attn, batch)

        x = torch.cat([x_mean, x_max, x_attn], dim=1)
        return self.fc_out(x)

class DuelingQNetwork(nn.Module):
    def __init__(self, input_dim: int, action_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
        self.value = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        self.advantage = NoisyLinear(hidden_dim, action_dim)
        self.value_scale = nn.Parameter(torch.tensor(0.1))
        self.advantage_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        x = self.shared(x)
        val = self.value_scale * self.value(x)
        adv = self.advantage_scale * self.advantage(x)
        return val + (adv - adv.mean(dim=1, keepdim=True))

    def reset_noise(self):
        if isinstance(self.advantage, NoisyLinear):
            self.advantage.reset_noise()


class NoisyLinear(nn.Module):
    def __init__(self, in_dim, out_dim, std_init=0.5):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.std_init = std_init

        self.weight_mu = nn.Parameter(torch.empty(out_dim, in_dim))
        self.weight_sigma = nn.Parameter(torch.empty(out_dim, in_dim))
        self.bias_mu = nn.Parameter(torch.empty(out_dim))
        self.bias_sigma = nn.Parameter(torch.empty(out_dim))

        self.register_buffer('weight_epsilon', torch.empty(out_dim, in_dim))
        self.register_buffer('bias_epsilon', torch.empty(out_dim))

        self.reset_parameters()
        self.reset_noise()

    def reset_parameters(self):
        mu_range = 1 / self.in_dim ** 0.5
        nn.init.uniform_(self.weight_mu, -mu_range, mu_range)
        nn.init.uniform_(self.bias_mu, -mu_range, mu_range)
        nn.init.constant_(self.weight_sigma, self.std_init / self.in_dim ** 0.5)
        nn.init.constant_(self.bias_sigma, self.std_init / self.out_dim ** 0.5)

    def reset_noise(self):
        epsilon_in = self._scale_noise(self.in_dim)
        epsilon_out = self._scale_noise(self.out_dim)
        self.weight_epsilon.copy_(epsilon_out.ger(epsilon_in))
        self.bias_epsilon.copy_(epsilon_out)

    def _scale_noise(self, size):
        noise = torch.randn(size)
        return noise.sign().mul_(noise.abs().sqrt_())

    def forward(self, x):
        if self.training:
            weight = self.weight_mu + self.weight_sigma * self.weight_epsilon
            bias = self.bias_mu + self.bias_sigma * self.bias_epsilon
        else:
            weight = self.weight_mu
            bias = self.bias_mu
        return F.linear(x, weight, bias)


class StateFusion(nn.Module):
    def __init__(self, gcn_dim, global_dim, out_dim):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(gcn_dim + global_dim, gcn_dim),
            nn.Sigmoid()
        )
        self.transform = nn.Sequential(
            nn.Linear(global_dim, gcn_dim),
            nn.LayerNorm(gcn_dim)
        )
        self.out_proj = nn.Linear(gcn_dim, out_dim)

    def forward(self, gcn_feat, global_feat):
        gate = self.gate(torch.cat([gcn_feat, global_feat], dim=1))
        fused = gcn_feat + gate * self.transform(global_feat)
        return self.out_proj(fused)


from torch_geometric.nn import GCNConv

class GCNPerceptionNetwork(nn.Module):
    """
    基于GCN的图感知网络
    """
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=3, dropout=0.3, use_ln=True):
        super().__init__()
        self.num_layers = num_layers
        self.dropout = dropout

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()

        self.convs.append(GCNConv(input_dim, hidden_dim))
        self.norms.append(nn.LayerNorm(hidden_dim) if use_ln else nn.Identity())

        for _ in range(1, num_layers - 1):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))
            self.norms.append(nn.LayerNorm(hidden_dim) if use_ln else nn.Identity())

        self.convs.append(GCNConv(hidden_dim, hidden_dim))
        self.norms.append(nn.LayerNorm(hidden_dim) if use_ln else nn.Identity())

        self.fc_out = nn.Sequential(
            nn.Linear(hidden_dim, output_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

    def forward(self, x, edge_index, edge_attr=None, batch=None):
        if hasattr(x, "x"):
            x = x.x
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            x = self.norms[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        return self.fc_out(global_mean_pool(x, batch))


class MLPPerceptionNetwork(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers=3, dropout=0.2, use_ln=True):
        super().__init__()
        layers = []
        for i in range(num_layers):
            in_dim = input_dim if i == 0 else hidden_dim
            layers.append(nn.Linear(in_dim, hidden_dim))
            if use_ln:
                layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(hidden_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x, edge_index=None, edge_attr=None, batch=None):
        """
        MLP版本的前向传播:
        - 保持和GAT网络一致的接口 (x, edge_index, edge_attr, batch)
        - 忽略图结构信息，只做简单的MLP特征提取
        """
        if hasattr(x, "x"):
            x = x.x
        if isinstance(x, torch.Tensor):
            x = x.mean(dim=0, keepdim=True)   # [N,F] → [1,F]
        return self.net(x)



class QNetwork(nn.Module):
    def __init__(self, input_dim, action_dim, hidden_dim=256, dropout=0.3, use_ln=True):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim) if use_ln else nn.Identity()
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim) if use_ln else nn.Identity()
        self.head = nn.Linear(hidden_dim, action_dim)

    def forward(self, x):
        x = F.relu(self.ln1(self.fc1(x)))
        x = F.relu(self.ln2(self.fc2(x)))
        return self.head(x)

# networks.py
import torch.nn as nn
import torch.nn.functional as F

class ActorCriticNetwork(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=128):
        super().__init__()
        self.fc = nn.Linear(state_dim, hidden_dim)
        self.actor = nn.Linear(hidden_dim, action_dim)
        self.critic = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        x = F.relu(self.fc(x))
        action_probs = F.softmax(self.actor(x), dim=-1)
        state_value = self.critic(x)
        return action_probs, state_value
