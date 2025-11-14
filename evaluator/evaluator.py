import numpy as np
from tqdm import tqdm

def evaluate(env, agent, config, logger=None, n_eval_episodes=10):
    episode_rewards = []
    waiting_list = []

    # 备份并禁用 epsilon
    has_eps = hasattr(agent, "epsilon")
    if has_eps:
        eps_backup = agent.epsilon
        agent.epsilon = 0.0

    # 在评估时关闭 env imitation reward（只评估 agent 学到的行为）
    if hasattr(env, "set_imitation_weight"):
        env.set_imitation_weight(0.0)
    else:
        setattr(env, "imitation_weight", 0.0)

    for _ in tqdm(range(n_eval_episodes), desc="Evaluation"):
        state = env.reset()
        done = False
        episode_reward = 0.0
        episode_waiting = []
        while not done:
            try:
                action = agent.act(state, training=False)
            except TypeError:
                edge_index = getattr(state, "edge_index", None)
                edge_attr = getattr(state, "edge_attr", None)
                action = agent.act(state, edge_index, edge_attr, training=False)

            next_state, reward, done, info = env.step(action)
            if next_state is None:
                break

            if info and 'waiting_count' in info:
                episode_waiting.append(info['waiting_count'])

            state = next_state
            episode_reward += float(reward)

        episode_rewards.append(episode_reward)
        waiting_list.append(float(np.mean(episode_waiting) if episode_waiting else 0.0))

    if has_eps:
        agent.epsilon = eps_backup

    if logger is not None:
        logger.log({
            'eval_avg_cumulative_reward': float(np.mean(episode_rewards)),
            'eval_avg_waiting': float(np.mean(waiting_list)),
        })

    return {
        "eval_rewards": episode_rewards,
        "avg_eval_cumulative_reward": float(np.mean(episode_rewards)),
        "avg_waiting": float(np.mean(waiting_list)),

    }