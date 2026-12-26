import os
import torch
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Data
import numpy as np
import pandas as pd
import pickle

class LazyRoadNetworkData(Data):
    def __init__(self, x, edge_index, y, segs, nid):
        super().__init__()
        self.x = x
        if edge_index.dim() != 2 or edge_index.size(0) != 2:
            edge_index = edge_index.t().contiguous()
        self.edge_index = edge_index
        self.y = y
        self.segs = segs
        self.nid = nid

    def __inc__(self, key, value, *args, **kwargs):
        if isinstance(key, tuple):
            key = key[0]
        if key == 'edge_index':
            return self.x.size(0)
        elif 'segs' in str(key):
            if 'subgraph' in str(key):
                return self.x.size(0)
            return 0
        return 0

class RoadNetworkDataset(Dataset):
    def __init__(self, file_paths, city_to_idx, root_dir):
        self.file_paths = file_paths
        self.city_to_idx = city_to_idx
        self.root_dir = root_dir

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        x_path, edge_index_path, seg_path, nid_path, city, city_idx = self.file_paths[idx]
        if os.name == 'nt':
            x_abs_path = os.path.join(self.root_dir, x_path)
            edge_index_abs_path = os.path.join(self.root_dir, edge_index_path)
            seg_abs_path = os.path.join(self.root_dir, seg_path)
            nid_abs_path = os.path.join(self.root_dir, nid_path)
        else:
            x_abs_path = os.path.join(self.root_dir, x_path).replace('\\', '/')
            edge_index_abs_path = os.path.join(self.root_dir, edge_index_path).replace('\\', '/')
            seg_abs_path = os.path.join(self.root_dir, seg_path).replace('\\', '/')
            nid_abs_path = os.path.join(self.root_dir, nid_path).replace('\\', '/')

        x = torch.load(x_abs_path).float().pin_memory()
        edge_index = torch.load(edge_index_abs_path).long().pin_memory()
        seg = torch.load(seg_abs_path)
        with open(nid_abs_path, 'rb') as f:
            nid = pickle.load(f)

            y = torch.zeros(len(self.city_to_idx)).pin_memory()
        y[city_idx] = 1

        data = LazyRoadNetworkData(x=x, edge_index=edge_index, y=y, segs=seg, nid=nid)
        return data

def save_dataset_split(all_file_paths, train_paths, val_paths, test_paths, root_dir, city_to_idx):
    split_data = []

    path_to_nodes = {info['x_path']: info['num_nodes'] for info in all_file_paths}
    path_to_valid_nodes = {info['x_path']: info['valid_num_node'] for info in all_file_paths}

    for paths in train_paths:
        x_path, edge_path, seg_path, nid_path, city, city_idx = paths
        country = os.path.basename(os.path.dirname(os.path.dirname(x_path)))
        split_data.append({
            'x_path': x_path,
            'edge_path': edge_path,
            'seg_path': seg_path,
            'nid_path': nid_path,
            'city': city,
            'country': country,
            'label': 'train',
            'city_idx': city_idx,
            'num_nodes': path_to_nodes[x_path],
            'valid_num_node': path_to_valid_nodes[x_path]
        })
    for paths in val_paths:
        x_path, edge_path, seg_path, nid_path, city, city_idx = paths
        country = os.path.basename(os.path.dirname(os.path.dirname(x_path)))
        split_data.append({
            'x_path': x_path,
            'edge_path': edge_path,
            'seg_path': seg_path,
            'nid_path': nid_path,
            'city': city,
            'country': country,
            'label': 'val',
            'city_idx': city_idx,
            'num_nodes': path_to_nodes[x_path],
            'valid_num_node': path_to_valid_nodes[x_path]
        })
    for paths in test_paths:
        x_path, edge_path, seg_path, nid_path, city, city_idx = paths
        country = os.path.basename(os.path.dirname(os.path.dirname(x_path)))
        split_data.append({
            'x_path': x_path,
            'edge_path': edge_path,
            'seg_path': seg_path,
            'nid_path': nid_path,
            'city': city,
            'country': country,
            'label': 'test',
            'city_idx': city_idx,
            'num_nodes': path_to_nodes[x_path],
            'valid_num_node': path_to_valid_nodes[x_path]
        })
    df = pd.DataFrame(split_data)
    csv_path = os.path.join(root_dir, 'dataset_split.csv')
    df.to_csv(csv_path, index=False, encoding='utf-8')

    return csv_path

def load_dataset_split(root_dir, city_to_idx, shuffle=True):
    csv_path = os.path.join(root_dir, 'dataset_split.csv')
    if not os.path.exists(csv_path):
        return None, None, None

    df = pd.read_csv(csv_path)

    train_df = df[df['label'] == 'train']
    val_df = df[df['label'] == 'val']
    test_df = df[df['label'] == 'test']

    if shuffle:
        train_df = train_df.sample(frac=1, random_state=42).reset_index(drop=True)
        val_df = val_df.sample(frac=1, random_state=42).reset_index(drop=True)
        test_df = test_df.sample(frac=1, random_state=42).reset_index(drop=True)

    train_paths = [[row['x_path'], row['edge_path'], row['seg_path'], row['nid_path'], row['city'], city_to_idx[row['city']]] for _, row in train_df.iterrows()]
    val_paths = [[row['x_path'], row['edge_path'], row['seg_path'], row['nid_path'], row['city'], city_to_idx[row['city']]] for _, row in val_df.iterrows()]
    test_paths = [[row['x_path'], row['edge_path'], row['seg_path'], row['nid_path'], row['city'],city_to_idx[row['city']]] for _, row in test_df.iterrows()]

    return train_paths, val_paths, test_paths

def create_road_network_dataloader(root_dir, batch_size=1, shuffle=True, train_ratio=0.7,
                                 val_ratio=0.15, use_existing_split=False, samples_per_city=None,
                                 memory_filter=None):
    all_file_paths = []
    cities = set()
    filtered_out_samples = []

    for country in os.listdir(root_dir):
        country_path = os.path.join(root_dir, country)
        if os.path.isdir(country_path):
            for city in os.listdir(country_path):
                city_path = os.path.join(country_path, city)
                if os.path.isdir(city_path):
                    if not city.startswith('.') and city not in ['.ipynb_checkpoints', '__pycache__', '.git']:
                        cities.add(city)
                        x_dir = os.path.join(city_path, 'x')
                        if os.path.exists(x_dir):
                            for file_name in os.listdir(x_dir):
                                if file_name.endswith('.pt'):
                                    cell_id = file_name.replace('.pt', '')
                                    x_path = os.path.join(city_path, 'x', f'{cell_id}.pt')
                                    edge_path = os.path.join(city_path, 'edge_index', f'{cell_id}.pt')
                                    seg_path = os.path.join(city_path, 'seg', f'{cell_id}.pt')
                                    nid_path = os.path.join(city_path, 'SelectNid', f'{cell_id}.pkl')

                                    if all(os.path.exists(p) for p in [x_path, edge_path, seg_path, nid_path]):
                                        try:
                                            with open(nid_path, 'rb') as f:
                                                nid = pickle.load(f)
                                            valid_num_node = len(nid)
                                        except Exception as e:
                                            continue
                                        if memory_filter is not None:
                                            min_valid, max_valid = memory_filter
                                            if not (min_valid <= valid_num_node <= max_valid):
                                                filtered_out_samples.append({
                                                    'x_path': os.path.relpath(x_path, root_dir),
                                                    'edge_path': os.path.relpath(edge_path, root_dir),
                                                    'seg_path': os.path.relpath(seg_path, root_dir),
                                                    'nid_path': os.path.relpath(nid_path, root_dir),
                                                    'city': city,
                                                    'country': country,
                                                    'num_nodes': torch.load(x_path).size(0),
                                                    'valid_num_node': valid_num_node
                                                })
                                                continue
                                        all_file_paths.append({
                                            'x_path': os.path.relpath(x_path, root_dir),
                                            'edge_path': os.path.relpath(edge_path, root_dir),
                                            'seg_path': os.path.relpath(seg_path, root_dir),
                                            'nid_path': os.path.relpath(nid_path, root_dir),
                                            'city': city,
                                            'country': country,
                                            'num_nodes': torch.load(x_path).size(0),
                                            'valid_num_node': valid_num_node
                                        })

    if filtered_out_samples:
        filtered_df = pd.DataFrame(filtered_out_samples)
        filtered_csv_path = os.path.join(root_dir, 'filtered_out_samples.csv')
        filtered_df.to_csv(filtered_csv_path, index=False, encoding='utf-8')

    if use_existing_split and os.path.exists(os.path.join(root_dir, 'dataset_split.csv')):
        city_to_idx = load_city_mapping_from_split_csv(root_dir)
    else:
        cities = sorted(list(cities))
        city_to_idx = {city: idx for idx, city in enumerate(cities)}
        save_city_mapping(city_to_idx, root_dir)

    split_csv_path = os.path.join(root_dir, 'dataset_split.csv')
    if use_existing_split and os.path.exists(split_csv_path):
        train_paths, val_paths, test_paths = load_dataset_split(root_dir, city_to_idx, shuffle=shuffle)
        if train_paths is None:
            use_existing_split = False

    if not use_existing_split:
        city_paths = {}
        for path_info in all_file_paths:
            city = path_info['city']
            if city not in city_paths:
                city_paths[city] = []
            city_paths[city].append(path_info)

        if samples_per_city is not None and samples_per_city > 0:
            for city, paths in city_paths.items():
                if len(paths) > samples_per_city:
                    sorted_paths = sorted(paths, key=lambda p: p['num_nodes'], reverse=True)
                    city_paths[city] = sorted_paths[:samples_per_city]

        train_paths = []
        val_paths = []
        test_paths = []

        for city, paths in city_paths.items():
            city_size = len(paths)
            if city_size == 0:
                continue

            if city_size < 3:
                train_paths.extend(paths)
                continue

            train_size = max(1, int(city_size * train_ratio))
            val_size = max(1, int(city_size * val_ratio))
            test_size = max(1, city_size - train_size - val_size)

            total_allocated = train_size + val_size + test_size
            if total_allocated > city_size:
                test_size = max(1, city_size - train_size - val_size)
                if test_size < 1:
                    test_size = 1
                    val_size = max(1, city_size - train_size - test_size)
                    train_size = city_size - val_size - test_size

            train_paths.extend(paths[:train_size])
            val_paths.extend(paths[train_size:train_size + val_size])
            test_paths.extend(paths[train_size + val_size:])

        train_paths = [[p['x_path'], p['edge_path'], p['seg_path'], p['nid_path'], p['city'], city_to_idx[p['city']]] for p in train_paths]
        val_paths = [[p['x_path'], p['edge_path'], p['seg_path'], p['nid_path'], p['city'], city_to_idx[p['city']]] for p in val_paths]
        test_paths = [[p['x_path'], p['edge_path'], p['seg_path'], p['nid_path'], p['city'], city_to_idx[p['city']]] for p in test_paths]

        save_dataset_split(all_file_paths, train_paths, val_paths, test_paths, root_dir, city_to_idx)

        if shuffle:
            np.random.shuffle(train_paths)
            np.random.shuffle(val_paths)
            np.random.shuffle(test_paths)
        save_dataset_split(all_file_paths, train_paths, val_paths, test_paths, root_dir, city_to_idx)

    train_dataset = RoadNetworkDataset(train_paths, city_to_idx, root_dir)
    val_dataset = RoadNetworkDataset(val_paths, city_to_idx, root_dir)
    test_dataset = RoadNetworkDataset(test_paths, city_to_idx, root_dir)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    class_counts = {city: 0 for city in city_to_idx}
    if use_existing_split and os.path.exists(split_csv_path):
        df = pd.read_csv(split_csv_path)
        train_df = df[df['label'] == 'train']
        for city in train_df['city']:
            class_counts[city] += 1
    else:
        for p in train_paths:
            city = p[4]
            class_counts[city] += 1

    return train_loader, val_loader, test_loader, city_to_idx, class_counts

def save_city_mapping(city_to_idx, root_dir):
    mapping_data = {
        'City': list(city_to_idx.keys()),
        'Index': list(city_to_idx.values()),
        'OneHot_Position': list(city_to_idx.values())
    }
    df = pd.DataFrame(mapping_data)

    csv_path = os.path.join(root_dir, 'city_mapping.csv')
    df.to_csv(csv_path, index=False, encoding='utf-8')

def load_city_mapping_from_split_csv(root_dir):
    csv_path = os.path.join(root_dir, 'dataset_split.csv')
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"{csv_path} does not exist")
    df = pd.read_csv(csv_path)
    mapping = dict(df[['city', 'city_idx']].drop_duplicates().values)
    return {str(city): int(idx) for city, idx in mapping.items()}
