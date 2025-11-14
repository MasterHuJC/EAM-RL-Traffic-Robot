import sys
import os
import argparse
import yaml
import torch

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from env.traffic_env import TrafficEnv
from agent.eam_agent import EAMAgent
from trainer.train import train
from evaluator.evaluator import evaluate
from utils.logger import setup_logger
from data.dataset import load_scenarios
from agent.ftc_agent import FTCAgent

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config/config.yaml', help='Path to config file')
    parser.add_argument('--mode', type=str, choices=['train', 'eval', 'test', 'all'], default='all', help='Run mode')
    return parser.parse_args()

def filter_valid_frames(scenarios):
    new_scenarios = []
    total_raw, total_valid = 0, 0
    for scenario in scenarios:
        valid_frames = []
        for frame in scenario:
            total_raw += 1
            if hasattr(frame, "edge_index") and hasattr(frame, "edge_attr"):
                if frame.edge_index.size(1) == frame.edge_attr.size(0):
                    valid_frames.append(frame)
                    total_valid += 1
        if valid_frames:
            new_scenarios.append(valid_frames)
    print(f"[INFO] 过滤合法帧: {total_valid}/{total_raw}")
    return new_scenarios

def main():
    args = parse_args()

    # Load config
    if not os.path.exists(args.config):
        raise FileNotFoundError(f"配置文件未找到: {args.config}")
    with open(args.config, encoding='utf-8') as f:
        config = yaml.safe_load(f)

    config['device'] = torch.device("cuda" if torch.cuda.is_available() and config.get("use_cuda", True) else "cpu")
    os.makedirs(config.get('model_save_path', 'checkpoints'), exist_ok=True)
    os.makedirs(os.path.dirname(config.get('log_path', 'results/log.txt')), exist_ok=True)
    logger = setup_logger(config['log_path'])
    logger.info(f"使用设备: {config['device']}")

    # 加载数据集
    train_scenarios = load_scenarios(config['train_data_path'], cache_path='./data/train_graphs.pkl', max_scenarios=10000)
    val_scenarios   = load_scenarios(config['val_data_path'],   cache_path='./data/val_graphs.pkl',   max_scenarios=5000)
    test_scenarios  = load_scenarios(config['test_data_path'],  cache_path='./data/test_graphs.pkl',  max_scenarios=5000)

    # 过滤非法帧
    train_scenarios = filter_valid_frames(train_scenarios)
    val_scenarios   = filter_valid_frames(val_scenarios)
    test_scenarios  = filter_valid_frames(test_scenarios)

    if not train_scenarios or sum(len(s) for s in train_scenarios) == 0:
        logger.error("[ERROR] 训练集为空或无有效帧，程序终止。")
        return
    if not val_scenarios or sum(len(s) for s in val_scenarios) == 0:
        logger.error("[ERROR] 验证集为空或无有效帧，程序终止。")
        return
    if not test_scenarios or sum(len(s) for s in test_scenarios) == 0:
        logger.error("[ERROR] 测试集为空或无有效帧，程序终止。")
        return

    # 构建环境（使用过滤后的数据）
    train_env = TrafficEnv(train_scenarios, max_steps=config['max_steps'], dist_threshold=config['dist_threshold'])
    val_env   = TrafficEnv(val_scenarios,   max_steps=config['max_steps'], dist_threshold=config['dist_threshold'])
    test_env  = TrafficEnv(test_scenarios,  max_steps=config['max_steps'], dist_threshold=config['dist_threshold'])

    if config.get('use_ftc', False):
        agent = FTCAgent(
            action_dim=train_env.action_space.n,
            mode=config.get('ftc_mode', 'fixed'),
            fixed_action=config.get('ftc_fixed_action', 0)
        )
    else:
        agent = EAMAgent(
            state_dim=config['node_feature_dim'],
            action_dim=train_env.action_space.n,
            config=config
        )

    if args.mode == 'train':
        train(train_env, agent, config, logger, val_env=val_env)
    elif args.mode == 'eval':
        evaluate(val_env, agent, config, logger)
    elif args.mode == 'test':
        evaluate(test_env, agent, config, logger)
    else:
        train(train_env, agent, config, logger, val_env=val_env)
        evaluate(test_env, agent, config, logger)

if __name__ == '__main__':
    main()
