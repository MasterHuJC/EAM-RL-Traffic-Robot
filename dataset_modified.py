
import json
import os
import numpy as np
import torch
from torch_geometric.data import Data
from typing import List, Dict

class ArgoverseDataset:
    def __init__(self, data_dir: str, dist_threshold: float = 10.0):
        self.data_dir = data_dir
        self.dist_threshold = dist_threshold
        self.scenario_files = self._find_scenario_files()
        self.type_map = {
            'VEHICLE': 0, 'PEDESTRIAN': 1, 'MOTORCYCLIST': 2, 
            'CYCLIST': 3, 'BUS': 4, 'STATIC': 5, 
            'BACKGROUND': 6, 'CONSTRUCTION': 7, 
            'RIDERLESS_BICYCLE': 8, 'UNKNOWN': 9
        }

    def _find_scenario_files(self) -> List[str]:
        """Recursively find all 'log_map_archive_*.json' files under data_dir."""
        files = []
        for root, _, filenames in os.walk(self.data_dir):
            for filename in filenames:
                if filename.startswith("log_map_archive_") and filename.endswith(".json"):
                    files.append(os.path.join(root, filename))
        print(f"[INFO] Found {len(files)} scenario files.")
        return files

    def __len__(self):
        return len(self.scenario_files)

    def __getitem__(self, idx):
        try:
            with open(self.scenario_files[idx], 'r') as f:
                data = json.load(f)
            return self._process_scenario(data)
        except Exception as e:
            print(f"[ERROR] Failed to load scenario {self.scenario_files[idx]}: {e}")
            return []

    def _process_scenario(self, scenario: Dict) -> List[Data]:
        tracks = scenario['tracks']
        frames = {}
        
        # Organize data by timestep
        for track in tracks:
            track_id = track['track_id']
            obj_type = track['object_type']
            for state in track['object_states']:
                t = state['timestep']
                pos = state['position'][:2]  # Only use (x,y)
                vel = state['velocity'][:2]
                heading = state['heading']
                speed = np.linalg.norm(vel)
                
                if t not in frames:
                    frames[t] = []
                frames[t].append({
                    'track_id': track_id,
                    'type': obj_type,
                    'position': pos,
                    'velocity': vel,
                    'heading': heading,
                    'speed': speed
                })
        
        # Process each frame into a graph
        graph_data = []
        for t in sorted(frames.keys()):
            agents = frames[t]
            if len(agents) == 0:
                continue
                
            # Node features: [x, y, vx, vy, speed, heading, one-hot-type]
            node_features = []
            for agent in agents:
                type_vec = [0] * len(self.type_map)
                type_vec[self.type_map.get(agent['type'], 9)] = 1
                features = [
                    agent['position'][0], agent['position'][1],
                    agent['velocity'][0], agent['velocity'][1],
                    agent['speed'],
                    agent['heading']
                ] + type_vec
                node_features.append(features)
            
            # Edge connections based on distance
            positions = np.array([agent['position'] for agent in agents])
            dist_matrix = np.linalg.norm(
                positions[:, None] - positions[None, :], axis=2)
            edge_index = []
            for i in range(len(agents)):
                for j in range(i+1, len(agents)):
                    if dist_matrix[i,j] < self.dist_threshold:
                        edge_index.append([i, j])
                        edge_index.append([j, i])  # Undirected graph
            
            if len(edge_index) == 0:
                edge_index = torch.empty((2,0), dtype=torch.long)
            else:
                edge_index = torch.tensor(edge_index, dtype=torch.long).t()
            
            graph_data.append(Data(
                x=torch.tensor(node_features, dtype=torch.float),
                edge_index=edge_index,
                t=t
            ))
        
        return graph_data
