import json
import matplotlib.pyplot as plt

# 你可以根据实际保存的文件名修改
curve_files = {
    # "MLP+DQN": r"E:\EAM-RL_TrafficBot\results\curve_dqn.json",
    # "GCN+DQN": r"E:\EAM-RL_TrafficBot\results\curve_gcn.json",
    # "PPO": r"E:\EAM-RL_TrafficBot\results\curve_ppo.json",
    "EAM-RL": r"E:\EAM-RL_TrafficBot\training.log.json"
}

plt.figure(figsize=(10, 4))

# (a) 奖励曲线
plt.subplot(1, 2, 1)
for label, file in curve_files.items():
    with open(file, 'r') as f:
        data = json.load(f)
    plt.plot(data["reward"], label=label)
plt.xlabel("Episode")
plt.ylabel("Reward")
plt.title("Reward Comparison")
plt.legend()

# (b) 平均等待时间曲线
plt.subplot(1, 2, 2)
for label, file in curve_files.items():
    with open(file, 'r') as f:
        data = json.load(f)
    plt.plot(data["waiting"], label=label)
plt.xlabel("Episode")
plt.ylabel("Waiting Number")
plt.title("Waiting Time Comparison")
plt.legend()

plt.tight_layout()
plt.savefig("./results/comparison1.png", dpi=300)
plt.show()