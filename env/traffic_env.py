import numpy as np
import torch
from gym import Env
from gym.spaces import Discrete, Box
from typing import List
from torch_geometric.data import Data

class TrafficEnv(Env):
    def __init__(self, all_scenarios: List[List[Data]], max_steps: int = 50, dist_threshold: float = 2.0):
        super().__init__()
        self.all_scenarios = all_scenarios
        self.max_steps = max_steps
        self.dist_threshold = dist_threshold

        self.type_map = {
            'VEHICLE': 0,
            'PEDESTRIAN': 1,
            'BICYCLE': 2
        }

        # 12种复合动作
        self.action_space = Discrete(12)
        self.action_map = [
            {"light": "红灯", "gesture": "停车", "voice": "无"},
            {"light": "绿灯", "gesture": "前方通行", "voice": "无"},
            {"light": "红黄闪", "gesture": "停车", "voice": "前方拥堵，请绕行"},
            {"light": "绿灯", "gesture": "左转通行", "voice": "无"},
            {"light": "绿灯", "gesture": "右转通行", "voice": "无"},
            {"light": "红灯", "gesture": "行人通行", "voice": "注意安全"},
            {"light": "绿灯", "gesture": "自行车通行", "voice": "无"},
            {"light": "红灯", "gesture": "应急车辆通行", "voice": "请让行"},
            {"light": "红黄闪", "gesture": "全体停车", "voice": "前方事故，请等待"},
            {"light": "绿灯", "gesture": "直行通行", "voice": "无"},
            {"light": "红灯", "gesture": "禁止通行", "voice": "无"},
            {"light": "绿灯", "gesture": "掉头通行", "voice": "无"},
        ]

        self.observation_space = Box(low=-np.inf, high=np.inf, shape=(50, 18), dtype=np.float32)

    def reset(self):
        self.current_scenario = self.all_scenarios[np.random.randint(len(self.all_scenarios))]
        self.current_step = 0
        return self._get_observation()

    def step(self, action: int):
        if not self.action_space.contains(action):
            raise ValueError(f"Action {action} is out of bounds! Valid actions: {list(range(self.action_space.n))}")

        action_info = self.action_map[action]
        light = action_info["light"]
        gesture = action_info["gesture"]
        voice = action_info["voice"]

        current_data = self.current_scenario[self.current_step]
        x = current_data.x.cpu().numpy()
        positions = x[:, :2]
        velocities = x[:, 2:4]
        headings = x[:, 5]
        types = x[:, 6:]

        moved_vel_sum = 0.0
        waiting_count = 0
        new_velocities = np.zeros_like(velocities)

        # 你可以根据light/gesture/voice的组合，灵活决定哪些agent allowed
        for i, (pos, vel, heading, type_vec) in enumerate(zip(positions, velocities, headings, types)):
            if not type_vec.any():
                obj_type = "UNKNOWN"
            else:
                type_idx = np.argmax(type_vec)
                obj_type = next((k for k, v in self.type_map.items() if v == type_idx), "UNKNOWN")

            allowed = False

            # 示例：根据gesture和light决定allowed
            if gesture == "前方通行" and light == "绿灯":
                allowed = True  # 所有车辆通行
            elif gesture == "行人通行" and light == "红灯" and obj_type == "PEDESTRIAN":
                allowed = True
            elif gesture == "左转通行" and light == "绿灯":
                # 你可以根据heading判断是否左转方向
                allowed = True  
            elif gesture == "右转通行" and light == "绿灯":
                # 你可以根据heading判断是否右转方向
                allowed = True
            elif gesture == "禁止通行" and light == "红灯":
                allowed = False 

            if allowed:
                new_velocities[i] = vel
                moved_vel_sum += np.linalg.norm(vel)
            else:
                waiting_count += 1

        collision = self._check_collisions(positions)
        reward = self._calculate_reward(moved_vel_sum, waiting_count, collision)

        self.current_step += 1
        done = self.current_step >= min(self.max_steps, len(self.current_scenario))

        next_obs = None if done else self._get_observation()
        info = {
            'moved_vel_sum': moved_vel_sum,
            'waiting_count': waiting_count,
            'collision': collision,
            'action_info': action_info
        }
        return next_obs, reward, done, info

    def _get_observation(self):
        data = self.current_scenario[self.current_step]
        data.batch = torch.zeros(data.x.size(0), dtype=torch.long)
        return data

    def _check_collisions(self, positions: np.ndarray) -> bool:
        if len(positions) < 2:
            return False
        dist_matrix = np.linalg.norm(positions[:, None] - positions[None, :], axis=2)
        np.fill_diagonal(dist_matrix, np.inf)
        return np.any(dist_matrix < self.dist_threshold)

    def _calculate_reward(self, moved_vel, waiting, collision):
        # 速度奖励 (提升系数)
        speed_reward = 3.0 * torch.sigmoid(torch.tensor(moved_vel / 15.0)).item()

        # 动态等待惩罚 (保持不变或略减)
        waiting_penalty = -0.8 * np.log(waiting + 1)

        # 碰撞惩罚（降低）
        collision_penalty = -3.0 if collision else 0

        # 通行效率奖励（提升系数）
        throughput = moved_vel / (moved_vel + waiting + 1e-6)
        throughput_reward = 4.0 * throughput

        # 阶段性奖励 shaping 示例（如每5步无碰撞奖励+1）
        shaping_reward = 0
        if self.current_step % 5 == 0 and not collision:
            shaping_reward += 1.0

        # 组合奖励
        total_reward = speed_reward + waiting_penalty + collision_penalty + throughput_reward + shaping_reward

        # 记录奖励成分
        self.last_reward_components = {
            'speed': speed_reward,
            'waiting': waiting_penalty,
            'collision': collision_penalty,
            'throughput': throughput_reward,
            'shaping': shaping_reward
        }

        return total_reward
