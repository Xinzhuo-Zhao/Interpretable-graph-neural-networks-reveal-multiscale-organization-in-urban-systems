from AdjSegment import node_searching
import torch
from torch_geometric.data import Data
import pandas as pd
import geopandas as gpd
import numpy as np
from typing import List, Dict
import os
import warnings
from tqdm import tqdm
import pickle
import json

warnings.filterwarnings('ignore')

def adj_to_edge_index(adj):

    if not torch.is_tensor(adj):
        adj = torch.tensor(adj)

    if adj.size(0) != adj.size(1):
        raise ValueError(f"Adjacency matrix must be square, got shape {adj.size()}")

    edge_index = torch.nonzero(adj).t()

    if edge_index.numel() > 0:
        max_idx = edge_index.max()
        if max_idx >= adj.size(0):
            raise ValueError(f"Invalid edge index: {max_idx} >= {adj.size(0)}")

    return edge_index

class RoadNetworkDataset:
    def __init__(self,
                 feature_columns: List[str],
                 distance_list: List[int],
                 save_dir: str,
                 num_workers: int = None):

        self.feature_columns = feature_columns
        self.distance_list = distance_list
        self.save_dir = save_dir
        self.num_workers = num_workers

        os.makedirs(save_dir, exist_ok=True)

        self.city_data = {}
        self.file_list = []
        self.unique_countries = set()
        self.country_to_idx = {}
        self.data_list = []

    def add_city_data(self,
                      city_name: str,
                      country: str,
                      data_paths: List[str]) -> List[int]:

        for path in data_paths:
            if not os.path.exists(path):
                raise FileNotFoundError(f"File not found: {path}")

        if city_name not in self.city_data:
            self.city_data[city_name] = {
                'files': [],
                'country': country
            }
        elif self.city_data[city_name]['country'] != country:
            raise ValueError(f"City {city_name} already exists with different country")

        start_idx = len(self.file_list)
        self.city_data[city_name]['files'].extend(data_paths)
        self.file_list.extend(data_paths)

        self.unique_countries.add(country)
        self.country_to_idx = {country: idx for idx, country
                               in enumerate(sorted(self.unique_countries))}

        self._save_country_mapping()

        return list(range(start_idx, len(self.file_list)))

    def _save_country_mapping(self):

        countries = sorted(self.unique_countries)
        num_countries = len(countries)

        one_hot_matrix = np.eye(num_countries)

        mapping_data = {
            'Country': countries,
            'TensorIndex': range(num_countries)
        }

        for i in range(num_countries):
            mapping_data[f'OneHot_{i}'] = one_hot_matrix[:, i]

        mapping_df = pd.DataFrame(mapping_data)
        mapping_df.to_csv(os.path.join(self.save_dir, 'country_mapping.csv'), index=False)

    def _process_network(self, file_path: str) -> None:

        network_gdf = gpd.read_file(file_path)
        required = {'Link_id', 'Interested_link_set', *self.feature_columns}
        missing = required - set(network_gdf.columns)
        if missing:
            raise ValueError(f"Missing input columns: {sorted(missing)}")
        if network_gdf.empty or network_gdf['Link_id'].isna().any() or not network_gdf['Link_id'].is_unique:
            raise ValueError("Input must contain roads with unique, non-null Link_id values")
        crs = network_gdf.crs
        if crs is None or not crs.is_projected or any(
            not np.isclose(axis.unit_conversion_factor, 1.0) for axis in crs.axis_info[:2]
        ):
            raise ValueError("Input geometry must use a projected CRS with metre units")
        original_index = network_gdf['Link_id']
        original_index_Set = set(network_gdf['Link_id'].to_list())

        x = torch.tensor(network_gdf[self.feature_columns].values, dtype=torch.float)
        if not torch.isfinite(x).all():
            raise ValueError("Feature columns must contain finite numeric values")

        lengths = network_gdf.geometry.length.values

        num_nodes = len(network_gdf)
        adj_matrix = torch.zeros((num_nodes, num_nodes))

        id_to_idx = {id_: idx for idx, id_ in enumerate(original_index)}

        for idx, row in network_gdf.iterrows():
            connected_ids = row['Interested_link_set']

            if isinstance(connected_ids, str):
                connected_ids = json.loads(connected_ids)
            if not isinstance(connected_ids, (list, tuple, np.ndarray)):
                raise ValueError("Interested_link_set must contain lists of matching Link_id values")
            if len(connected_ids):
                for target_id in connected_ids:
                    if target_id in original_index_Set:
                        source_idx = id_to_idx[row['Link_id']]
                        target_idx = id_to_idx[target_id]
                        adj_matrix[source_idx, target_idx] = 1
                        adj_matrix[target_idx, source_idx] = 1

        mapping_df = pd.DataFrame({
            'link_id': original_index,
            'matrix_position': range(len(network_gdf))
        })

        adj_matrix = adj_matrix.long()
        edge_index = adj_to_edge_index(adj_matrix)
        del adj_matrix

        y = torch.zeros(1, 1)

        cell_id = os.path.splitext(os.path.basename(file_path))[0].removesuffix('_normalized')

        components = ['x', 'edge_index', 'y', 'seg']
        for component in components:
            component_dir = os.path.join(self.save_dir, component)
            os.makedirs(component_dir, exist_ok=True)

        try:

            args = {
                'distance': self.distance_list,
                'mode': 'subgraph',
                'num_workers': self.num_workers,
            }
            seg_info = node_searching(edge_index, lengths, args, cell_id, self.save_dir)

            torch.save(x, os.path.join(self.save_dir, 'x', f'{cell_id}.pt'))
            torch.save(edge_index, os.path.join(self.save_dir, 'edge_index', f'{cell_id}.pt'))
            torch.save(y, os.path.join(self.save_dir, 'y', f'{cell_id}.pt'))
            torch.save(seg_info, os.path.join(self.save_dir, 'seg', f'{cell_id}.pt'))

            mapping_df.to_csv(os.path.join(self.save_dir, f'{cell_id}_link_mapping.csv'), index=False)

        except Exception as e:

            self._clean_corrupted_files(cell_id)
            raise e

        return

    def process_all_data(self) -> List[Data]:

        print(f"Checking previously processed files...")

        processed_files = set()
        corrupted_files = set()
        if os.path.exists(self.save_dir):

            x_dir = os.path.join(self.save_dir, 'x')
            if os.path.exists(x_dir):
                for f in os.listdir(x_dir):
                    cell_id = f.replace('.pt', '')
                    if self._check_file_integrity(cell_id):
                        processed_files.add(cell_id)
                    else:
                        corrupted_files.add(cell_id)

        if corrupted_files:
            print(f"Found {len(corrupted_files)} corrupted files. Cleaning up...")
            for cell_id in corrupted_files:
                self._clean_corrupted_files(cell_id)

        remaining_files = []
        for file_path in self.file_list:
            cell_id = os.path.splitext(os.path.basename(file_path))[0].removesuffix('_normalized')
            if cell_id not in processed_files:
                remaining_files.append(file_path)

        print(f"Total files: {len(self.file_list)}")
        print(f"Valid processed files: {len(processed_files)}")
        print(f"Corrupted files: {len(corrupted_files)}")
        print(f"Files remaining: {len(remaining_files)}")

        if not remaining_files:
            print("All files have already been processed!")
            return self._load_processed_data()

        print(f"Processing remaining files...")

        for i, file_path in enumerate(remaining_files, 1):
            try:
                print(f"Processing file {i}/{len(remaining_files)}: {file_path}")
                self._process_network(file_path)
            except Exception as e:
                print(f"Error processing file {file_path}: {str(e)}")
                continue

        print("Data processing complete!")
        return self._load_processed_data()

    def _check_file_integrity(self, cell_id: str) -> bool:

        try:
            components = ['x', 'edge_index', 'y', 'seg']
            for component in components:
                file_path = os.path.join(self.save_dir, component, f'{cell_id}.pt')

                if not os.path.exists(file_path):
                    return False

                try:
                    data = torch.load(file_path)

                    if data is None or (isinstance(data, torch.Tensor) and data.nelement() == 0):
                        return False
                except (RuntimeError, EOFError, pickle.UnpicklingError):
                    return False

            mapping_file = os.path.join(self.save_dir, f'{cell_id}_link_mapping.csv')
            if not os.path.exists(mapping_file):
                return False
            try:
                pd.read_csv(mapping_file)
            except pd.errors.EmptyDataError:
                return False

            return True
        except Exception as e:
            print(f"Error checking file {cell_id}: {str(e)}")
            return False

    def _clean_corrupted_files(self, cell_id: str):

        try:

            components = ['x', 'edge_index', 'y', 'seg']
            for component in components:
                file_path = os.path.join(self.save_dir, component, f'{cell_id}.pt')
                if os.path.exists(file_path):
                    os.remove(file_path)

            mapping_file = os.path.join(self.save_dir, f'{cell_id}_link_mapping.csv')
            if os.path.exists(mapping_file):
                os.remove(mapping_file)

        except Exception as e:
            print(f"Error cleaning up file {cell_id}: {str(e)}")

    def _load_processed_data(self) -> List[Data]:

        print("Loading all processed data...")

        x_dir = os.path.join(self.save_dir, 'x')
        processed_files = [f.replace('.pt', '') for f in os.listdir(x_dir)]
        data_list = []
        failed_files = []

        for cell_id in tqdm(processed_files, desc="Loading data"):
            try:

                x = torch.load(os.path.join(self.save_dir, 'x', f'{cell_id}.pt'))
                edge_index = torch.load(os.path.join(self.save_dir, 'edge_index', f'{cell_id}.pt'))
                y = torch.load(os.path.join(self.save_dir, 'y', f'{cell_id}.pt'))
                seg = torch.load(os.path.join(self.save_dir, 'seg', f'{cell_id}.pt'))

                data_list.append(cell_id)
            except Exception as e:
                print(f"Error loading file {cell_id}: {str(e)}")
                failed_files.append(cell_id)
                continue

        if failed_files:
            print(f"Warning: {len(failed_files)} files failed to load. They will be marked as corrupted and reprocessed on the next run.")
            for cell_id in failed_files:
                self._clean_corrupted_files(cell_id)

        print(f"Successfully loaded {len(data_list)} data objects")
        return data_list

    def get_data_list(self) -> List[Data]:

        if not self.data_list:
            return self.process_all_data()
        return

    def get_country_mapping(self) -> Dict[str, int]:

        return self.country_to_idx

    def get_city_info(self) -> Dict[str, Dict]:

        return self.city_data

    def __len__(self) -> int:

        return len(self.file_list)

    def __getitem__(self, idx: int) -> Data:

        if not self.data_list:
            self.process_all_data()
        return
