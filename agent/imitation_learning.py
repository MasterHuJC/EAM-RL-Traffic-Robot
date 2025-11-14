import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from networks import PerceptionNetwork, DuelingQNetwork


class ImitationLearner:
    """
    模仿学习训练器，训练 Q 网络拟合 expert 的动作策略（离线行为克隆）
    """
    def __init__(
        self,
        config: dict,
        dataset,
        device: torch.device = torch.device('cpu'),
    ):
        self.config = config
        self.device = device

        # 模型结构
        self.perception_net = PerceptionNetwork(
            input_dim=config['node_feature_dim'],
            hidden_dim=config['perception_hidden_dim'],
            output_dim=config['perception_output_dim'],
            gnn_type=config.get('gnn_type', 'gcn'),
            num_layers=config.get('gnn_layers', 2),
            dropout=config.get('dropout', 0.1),
            use_bn=config.get('use_bn', True)
        ).to(device)

        self.q_net = DuelingQNetwork(
            input_dim=config['perception_output_dim'],
            action_dim=config['action_dim'],
            hidden_dim=config.get('dueling_hidden_dim', 128)
        ).to(device)

        self.dataset = dataset
        self.dataloader = DataLoader(dataset, batch_size=config['bc_batch_size'], shuffle=True)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(
            list(self.perception_net.parameters()) + list(self.q_net.parameters()),
            lr=config['bc_lr']
        )

    def train(self, epochs=10):
        for epoch in range(epochs):
            total_loss = 0
            for data in tqdm(self.dataloader, desc=f"Epoch {epoch+1}/{epochs}"):
                data = data.to(self.device)
                x, edge_index, batch = data.x, data.edge_index, data.batch
                expert_action = data.y  # 假设 y 为 expert label (action index)

                self.optimizer.zero_grad()
                state_embed = self.perception_net(x, edge_index, batch)
                q_values = self.q_net(state_embed)

                loss = self.criterion(q_values, expert_action)
                loss.backward()
                self.optimizer.step()

                total_loss += loss.item()

            avg_loss = total_loss / len(self.dataloader)
            print(f"[Epoch {epoch+1}] BC Loss: {avg_loss:.4f}")

    def evaluate(self, test_loader):
        self.perception_net.eval()
        self.q_net.eval()

        correct = 0
        total = 0

        with torch.no_grad():
            for data in test_loader:
                data = data.to(self.device)
                x, edge_index, batch = data.x, data.edge_index, data.batch
                expert_action = data.y

                state_embed = self.perception_net(x, edge_index, batch)
                q_values = self.q_net(state_embed)
                pred_action = q_values.argmax(dim=1)

                correct += (pred_action == expert_action).sum().item()
                total += expert_action.size(0)

        acc = correct / total
        print(f"Evaluation Accuracy: {acc:.4f}")
        return acc

    def save_model(self, path):
        torch.save({
            'perception': self.perception_net.state_dict(),
            'q_net': self.q_net.state_dict()
        }, path)

    def load_model(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        self.perception_net.load_state_dict(checkpoint['perception'])
        self.q_net.load_state_dict(checkpoint['q_net'])
