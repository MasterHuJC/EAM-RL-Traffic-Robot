import os
import json
import numpy as np
from datetime import datetime

class Logger:
    """Logger for training and evaluation metrics."""
    def __init__(self, log_path):
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        self.log_path = log_path
        self.log_file = open(log_path, 'w', encoding='utf-8')  # 添加编码参数

    def log(self, metrics):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_entry = {'timestamp': timestamp, **metrics}
        log_entry = self._convert_numpy(log_entry)
        self.log_file.write(json.dumps(log_entry, ensure_ascii=False) + '\n')  # 添加ensure_ascii=False
        self.log_file.flush()

    def _convert_numpy(self, obj):
        """Recursively convert numpy types to native Python types."""
        if isinstance(obj, dict):
            return {k: self._convert_numpy(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_numpy(i) for i in obj]
        elif isinstance(obj, tuple):
            return tuple(self._convert_numpy(i) for i in obj)
        elif isinstance(obj, np.generic):  # e.g. np.float32, np.int64
            return obj.item()
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return obj

    def info(self, message):
        self._print_and_save("INFO", message)

    def warning(self, message):
        self._print_and_save("WARNING", message)

    def error(self, message):
        self._print_and_save("ERROR", message)

    def debug(self, message):
        self._print_and_save("DEBUG", message)

    def _print_and_save(self, level, message):
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        formatted_message = f"[{timestamp}] {level}: {message}"
        print(formatted_message)
        self.log_file.write(json.dumps({
            'timestamp': timestamp,
            'level': level,
            'message': message
        }, ensure_ascii=False) + '\n')  # 添加ensure_ascii=False
        self.log_file.flush()

    def close(self):
        if hasattr(self, 'log_file') and not self.log_file.closed:
            self.log_file.close()

    def now(self):
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    def __del__(self):
        self.close()

def setup_logger(log_path):
    return Logger(log_path)

def log_and_print(logger, metrics):
    converted_metrics = logger._convert_numpy(metrics)
    logger.log(metrics)
    print(json.dumps(converted_metrics, indent=2, ensure_ascii=False))  # 添加ensure_ascii=False