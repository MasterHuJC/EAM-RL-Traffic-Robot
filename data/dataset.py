import os
import pickle
import re
import json
from typing import List

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from tqdm import tqdm

class ArgoverseDataset:
    def __init__(self, data_dir: str, dist_threshold: float = 10.0):
        self.data_dir = data_dir
        self.dist_threshold = dist_threshold
        self.scenario_files = self._find_scenario_files()
        self.type_map = {'vehicle': 0, 'pedestrian': 1, 'cyclist': 2}
        self.type_alias = {'motorcyclist': 'vehicle', 'bus': 'vehicle', 'riderless_bicycle': 'cyclist'}
        self.ignore_types = {'background', 'static', 'construction', 'unknown'}

    def _find_scenario_files(self) -> List[str]:
        files = []
        for root, _, filenames in os.walk(self.data_dir):
            for filename in filenames:
                if filename.endswith('.parquet') and filename.startswith('scenario_'):
                    files.append(os.path.join(root, filename))
        return files

    def __len__(self):
        return len(self.scenario_files)

    def __getitem__(self, idx):
        try:
            parquet_path = self.scenario_files[idx]
            df = pd.read_parquet(parquet_path)
            json_path = self._find_map_json(parquet_path)
            map_info = self._load_map_json(json_path) if json_path else None
            graphs = self._process_scenario(df, map_info)
            return graphs if graphs else []
        except Exception as e:
            print(f"[Error] Failed to load scenario {idx}: {e}")
            return []

    def _find_map_json(self, parquet_path: str):
        parquet_name = os.path.basename(parquet_path)
        match = re.match(r"scenario_(.*)\.parquet", parquet_name)
        if not match:
            return None
        scene_id = match.group(1)
        json_name = f'log_map_archive_{scene_id}.json'
        json_path = os.path.join(os.path.dirname(parquet_path), json_name)
        return json_path if os.path.exists(json_path) else None

    def _load_map_json(self, json_path: str):
        try:
            with open(json_path, 'r') as f:
                return json.load(f)
        except Exception as e:
            print(f"[Warning] Failed to load map json: {json_path}, {e}")
            return None

    def _extract_lane_centerlines(self, map_info):
        if not map_info or 'lane_segments' not in map_info:
            return None
        points = []
        for lane in map_info['lane_segments']:
            if 'centerline' in lane:
                for pt in lane['centerline']:
                    points.append([pt['x'], pt['y']])
        return np.array(points) if points else None

    def _process_scenario(self, df: pd.DataFrame, map_info=None) -> List[Data]:
        graph_data = []
        lane_centers = self._extract_lane_centerlines(map_info) if map_info else None

        for t, group in df.groupby('timestep'):
            agents = group.to_dict('records')
            if len(agents) == 0:
                continue

            node_features, valid_idx_map = [], {}
            for idx, agent in enumerate(agents):
                if not all(k in agent for k in ('position_x', 'position_y', 'velocity_x', 'velocity_y', 'heading')):
                    continue
                type_vec = [0] * len(self.type_map)
                obj_type = agent.get('object_type', 'unknown').lower()
                if obj_type in self.type_map:
                    type_vec[self.type_map[obj_type]] = 1

                pos_x, pos_y = agent['position_x'], agent['position_y']
                if np.isnan(pos_x) or np.isnan(pos_y):
                    continue

                features = [
                    (pos_x - 4000) / 500,
                    (pos_y - 1500) / 500,
                    agent['velocity_x'] / 15.0,
                    agent['velocity_y'] / 15.0,
                    np.linalg.norm([agent['velocity_x'], agent['velocity_y']]) / 15.0,
                    agent['heading'] / np.pi
                ] + type_vec

                pos = np.array([pos_x, pos_y])
                if lane_centers is not None and len(lane_centers) > 0:
                    min_dist = float(np.min(np.linalg.norm(lane_centers - pos, axis=1)))
                else:
                    min_dist = -1.0
                features.append(min_dist / 50.0)

                if len(agents) > 1:
                    others = np.array([[a['position_x'], a['position_y']] for j, a in enumerate(agents) if j != idx])
                    min_other_dist = np.min(np.linalg.norm(others - pos, axis=1))
                else:
                    min_other_dist = -1.0
                features.append(min_other_dist / 50.0)

                valid_idx_map[len(node_features)] = idx
                node_features.append(features)

            if not node_features:
                continue

            positions = np.array([[agents[valid_idx_map[i]]['position_x'], agents[valid_idx_map[i]]['position_y']] for i in range(len(node_features))])
            if np.any(np.isnan(positions)) or np.any(np.isinf(positions)):
                print(f"[Error] timestep {t} has invalid positions, skipped")
                continue

            dist_matrix = np.linalg.norm(positions[:, None] - positions[None, :], axis=2)
            edge_index_list = []
            for i in range(len(node_features)):
                for j in range(len(node_features)):
                    if i != j and dist_matrix[i, j] < self.dist_threshold:
                        edge_index_list.append([i, j])

            if not all(isinstance(e, (list, tuple)) and len(e) == 2 for e in edge_index_list):
                print(f"[Error] Invalid edge pair in timestep {t}, skipped")
                continue

            if len(edge_index_list) == 0:
                edge_index = torch.empty((2, 0), dtype=torch.long)
                edge_attr = torch.empty((0, 1), dtype=torch.float)
            else:
                edge_index_arr = np.array(edge_index_list, dtype=np.int64)
                if edge_index_arr.ndim != 2 or edge_index_arr.shape[1] != 2:
                    print(f"[Error] Bad edge_index shape: {edge_index_arr.shape}, t={t}")
                    continue
                edge_index = torch.from_numpy(edge_index_arr).t().contiguous()
                edge_attr = torch.ones(edge_index.size(1), 1, dtype=torch.float)

            if edge_index.size(1) != edge_attr.size(0):
                print(f"[Error] Mismatch edge_index {edge_index.size()} vs edge_attr {edge_attr.size()} at t={t}")
                continue

            graph_data.append(Data(
                x=torch.tensor(node_features, dtype=torch.float),
                edge_index=edge_index,
                edge_attr=edge_attr,
                y=torch.tensor([t], dtype=torch.long),
                t=t
            ))

        return graph_data

def load_scenarios(data_path: str, cache_path: str = None, max_scenarios: int = None) -> List[List[Data]]:
    # 如果缓存存在，直接加载缓存
    if cache_path and os.path.exists(cache_path):
        print(f"[INFO] Loading cached scenarios from {cache_path}")
        with open(cache_path, 'rb') as f:
            return pickle.load(f)

    # 否则正常加载原始数据
    dataset = ArgoverseDataset(data_path)
    all_graphs = []
    total = len(dataset) if max_scenarios is None else min(len(dataset), max_scenarios)

    for i in tqdm(range(total), desc=f"Loading scenarios from {data_path}"):
        try:
            graphs = dataset[i]
            if graphs and isinstance(graphs, list) and all(isinstance(g, Data) for g in graphs):
                all_graphs.append(graphs)
            else:
                print(f"[Warning] Skipped scenario index {i} due to empty or invalid graph.")
        except Exception as e:
            print(f"[Error] Failed to load scenario {i}: {str(e)}")
            continue

    # 保存缓存文件
    if cache_path:
        print(f"[INFO] Saving scenarios cache to {cache_path}")
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, 'wb') as f:
            pickle.dump(all_graphs, f)

    return all_graphs
