import numpy as np

def calculate_metrics(rewards):
    """Calculate various performance metrics."""
    rewards = np.array(rewards)
    return {
        'avg_reward': np.mean(rewards),
        'max_reward': np.max(rewards),
        'min_reward': np.min(rewards),
        'median_reward': np.median(rewards),
        'std_reward': np.std(rewards),
        'last_10_avg': np.mean(rewards[-10:]) if len(rewards) >= 10 else np.nan,
        'last_reward': rewards[-1] if len(rewards) > 0 else np.nan
    }
