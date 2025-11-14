import numpy as np
import torch
import random
import os
from tqdm import tqdm
import matplotlib.pyplot as plt
from utils.logger import Logger
from utils.metrics import calculate_metrics
from evaluator.evaluator import evaluate

def train(env, agent, config, logger):
    """Training loop for EAM-RL agent."""

    action_count = np.zeros(env.action_space.n)
    
    # 设置随机种子，确保结果可复现
    seed = config.get('seed', 42)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # 确保结果目录存在
    os.makedirs(config.get('result_path', './results'), exist_ok=True)
    os.makedirs(config.get('model_save_path', './checkpoints'), exist_ok=True)

    episode_rewards = []
    loss_list = []
    throughput_list = []
    waiting_list = []
    collision_list = []


    best_reward = -np.inf
    converged_step = None

    eval_interval = config.get('eval_interval', 10)

    for episode in tqdm(range(config['num_episodes']), desc="Training"):
        state = env.reset()
        episode_reward = 0
        episode_loss = []
        episode_throughput = []
        episode_waiting = []
        episode_collision = []
        done = False

        while not done:
            edge_index = state.edge_index
            action = agent.act(state.x, edge_index)
            if action < 0 or action >= env.action_space.n:
                raise ValueError(f"动作编号越界: {action}")
            action_count[action] += 1
            next_state, reward, done, info = env.step(action)
            if next_state is None or next_state.x is None:
                break

            agent.remember(state.x, edge_index, action, reward, next_state.x, next_state.edge_index, done)
            loss = agent.learn()
            if loss is not None:
                episode_loss.append(loss)

            # 统计通行效率、等待数、碰撞率
            if info:
                if 'moved_vel_sum' in info:
                    episode_throughput.append(info['moved_vel_sum'])
                if 'waiting_count' in info:
                    episode_waiting.append(info['waiting_count'])
                if 'collision' in info:
                    episode_collision.append(int(info['collision']))

            state = next_state
            episode_reward += reward

        episode_rewards.append(episode_reward)
        if episode_loss:
            avg_loss = np.mean(episode_loss)
            loss_list.append(avg_loss)
        else:
            avg_loss = 0

        throughput_list.append(np.mean(episode_throughput) if episode_throughput else 0)
        waiting_list.append(np.mean(episode_waiting) if episode_waiting else 0)
        collision_list.append(np.mean(episode_collision) if episode_collision else 0)

        logger.log({
            "episode": episode,
            "reward": episode_reward,
            "avg_reward": np.mean(episode_rewards[-100:]),
            "max_reward": np.max(episode_rewards),
            "epsilon": agent.epsilon,
            "loss": avg_loss,
            "throughput": throughput_list[-1],
            "waiting": waiting_list[-1],
            "collision_rate": collision_list[-1]
        })

        # episode结束后，衰减epsilon
        if hasattr(agent, 'epsilon_strategy'):
            if agent.epsilon_strategy == 'exponential':
                agent.epsilon = max(agent.epsilon_end, agent.epsilon * agent.epsilon_decay)
            elif agent.epsilon_strategy == 'linear':
                decay_rate = (agent.config['epsilon_start'] - agent.epsilon_end) / agent.epsilon_decay_steps
                agent.epsilon = max(agent.epsilon_end, agent.config['epsilon_start'] - decay_rate * episode)

        # 计算最近100集平均reward
        metrics = calculate_metrics(episode_rewards)

        # tqdm 输出
        if (episode + 1) % 10 == 0:
            tqdm.write(
                f"Ep {episode+1} | Reward: {episode_reward:.2f} | Avg: {metrics['avg_reward']:.2f} | "
                f"Eps: {agent.epsilon:.3f} | Loss: {avg_loss:.4f}"
            )

        # 保存最优模型
        if episode_reward > best_reward:
            best_reward = episode_reward
            agent.save(os.path.join(config['model_save_path'], 'best_model.pth'))

        # 定期保存
        if episode % 100 == 0:
            agent.save(os.path.join(config['model_save_path'], f'model_ep{episode}.pth'))

        # 提前收敛判断
        if metrics['avg_reward'] > 120:  # 阈值可调
            tqdm.write(f"[{logger.now()}] INFO: 奖励已收敛，提前停止训练")
            break

        # === 定期评估 ===
        if (episode + 1) % eval_interval == 0:
            eval_metrics = evaluate(env, agent, config, logger, n_eval_episodes=100)
            tqdm.write(f"[Eval] Ep {episode+1} | Eval Reward: {eval_metrics['avg_eval_reward']:.2f}")

    # === 训练完成统计与可视化 ===
    print("\n=== 训练完成 ===")

    # 奖励曲线
    plt.figure()
    plt.plot(episode_rewards)
    plt.title("Reward Curve")
    plt.xlabel("Episode")
    plt.ylabel("Reward")
    plt.savefig(os.path.join(config.get('result_path', './results'), "reward_curve.png"))

    # 损失曲线
    plt.figure()
    plt.plot(loss_list)
    plt.title("Loss Curve")
    plt.xlabel("Episode")
    plt.ylabel("Avg Loss")
    plt.savefig(os.path.join(config.get('result_path', './results'), "loss_curve.png"))

    # 通行效率
    if throughput_list:
        plt.figure()
        plt.plot(throughput_list)
        plt.title("Throughput Curve")
        plt.xlabel("Episode")
        plt.ylabel("Throughput")
        plt.savefig(os.path.join(config.get('result_path', './results'), "throughput_curve.png"))

    # 等待数
    if waiting_list:
        plt.figure()
        plt.plot(waiting_list)
        plt.title("Waiting Count Curve")
        plt.xlabel("Episode")
        plt.ylabel("Waiting Count")
        plt.savefig(os.path.join(config.get('result_path', './results'), "waiting_curve.png"))

    # 碰撞率
    if collision_list:
        plt.figure()
        plt.plot(collision_list)
        plt.title("Collision Rate Curve")
        plt.xlabel("Episode")
        plt.ylabel("Collision Rate")
        plt.savefig(os.path.join(config.get('result_path', './results'), "collision_curve.png"))

    # 训练/评估结束后画图
    plt.bar(range(12), action_count)
    plt.xlabel("Action Index")
    plt.ylabel("Count")
    plt.title("Action Distribution")
    plt.savefig("results/action_distribution.png")

    # 保存曲线数据
    import json
    def to_pylist(x):
        return x.tolist() if isinstance(x, np.ndarray) else list(map(float, x))

    curve_data = {
        "reward": to_pylist(episode_rewards),

        "waiting": to_pylist(waiting_list),

        "throughput": to_pylist(throughput_list),

    }
    curve_file = os.path.join(config.get('result_path', './results'), config.get('curve_file', 'curve.json'))
    with open(curve_file, 'w', encoding='utf-8') as f:
        json.dump(curve_data, f, ensure_ascii=False)
        
    # 保存最终模型
    final_model_path = os.path.join(config.get('model_save_path', 'checkpoints'), 'final_model.pth')
    agent.save(final_model_path)
    logger.info(f"最终模型已保存: {final_model_path}")
        
    return {
        "episode_rewards": episode_rewards,

        "waiting": waiting_list,
        "throughput": throughput_list,

    }