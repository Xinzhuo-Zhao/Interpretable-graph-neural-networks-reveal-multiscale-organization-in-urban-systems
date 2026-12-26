import torch
import os
import multiprocessing as mp
from functools import partial
import shutil
import heapq

def adj_to_edge_index(adj):
    edges = torch.nonzero(adj, as_tuple=False).t()
    return edges

def BFS_Searching(edge_index, start, distance_lim, n_length, record=None, out_type="subgraph"):
    lengths = torch.as_tensor(n_length, dtype=torch.float64).cpu()
    if lengths.ndim != 1 or not torch.isfinite(lengths).all() or (lengths < 0).any():
        raise ValueError("n_length must contain finite, non-negative road lengths")
    if out_type not in ("subgraph", "nodegraph"):
        raise ValueError("out_type must be 'subgraph' or 'nodegraph'")
    num_node = len(lengths)
    edge_index = torch.as_tensor(edge_index, dtype=torch.long).cpu()
    if edge_index.ndim != 2 or edge_index.size(0) != 2:
        raise ValueError("edge_index must have shape [2, num_edges]")
    if edge_index.numel() and (edge_index.min() < 0 or edge_index.max() >= num_node):
        raise ValueError("edge_index contains an invalid node ID")
    if record is None:
        record = torch.zeros((3, num_node), dtype=torch.float64)
        record[1].fill_(float("inf"))
    elif record.shape != (3, num_node):
        raise ValueError("record shape does not match n_length")

    adj_list = [[] for _ in range(num_node)]
    for src, dst in edge_index.t().tolist():
        adj_list[src].append(dst)

    if isinstance(start, set):
        start = sorted(start)
    for node in torch.as_tensor(start, dtype=torch.long).reshape(-1).tolist():
        if not 0 <= node < num_node:
            raise ValueError("start contains an invalid node ID")
        if record[0, node] == 0:
            record[0, node] = 1
            record[1, node] = lengths[node]
            record[2, node] = node

    frontier = torch.where(record[0] == 1)[0].tolist()
    queue = [(record[1, node].item(), node) for node in frontier]
    heapq.heapify(queue)
    selected = []
    while queue:
        distance, node = heapq.heappop(queue)
        if record[0, node] == 2 or distance != record[1, node].item():
            continue
        if distance >= distance_lim:
            break
        record[0, node] = 2
        selected.append(node)
        for neighbor in adj_list[node]:
            if record[0, neighbor] == 2:
                continue
            new_distance = distance + lengths[neighbor].item()
            if new_distance < record[1, neighbor].item():
                record[0, neighbor] = 1
                record[1, neighbor] = new_distance
                record[2, neighbor] = node
                heapq.heappush(queue, (new_distance, neighbor))

    target_node = sorted(selected)
    node_ids = torch.tensor(target_node, dtype=torch.long)
    ends = torch.where(record[0] == 1)[0]
    mean_distance = record[1, node_ids].mean()
    if out_type == "subgraph":
        subID = dict(enumerate(target_node))
        mapping = torch.full((num_node,), -1, dtype=torch.long)
        mapping[node_ids] = torch.arange(len(target_node))
        remapped = mapping[edge_index]
        new_edges = remapped[:, (remapped >= 0).all(dim=0)]
        if new_edges.numel() == 0:

            new_edges = torch.empty(0, dtype=torch.long)
        return new_edges, record, ends, subID, mean_distance.item()

    node_g = torch.zeros(num_node)
    node_g[node_ids] = 1
    return node_g, record, ends, set(target_node), mean_distance

def process_single_node(n, edge_index, n_length, distance_list, mode, temp_dir):

    out_record = list()

    n = int(n)

    node_dir = os.path.join(temp_dir, f"node_{n}")
    os.makedirs(node_dir, exist_ok = True)

    record = None
    ends = None

    for d_idx, d in enumerate(distance_list):
        if out_record.__len__() == 0:
            out_graph, record, ends, mapID, mean_distance = BFS_Searching(edge_index, [n], d, n_length, out_type=mode)
        else:
            out_graph, record, ends, mapID, mean_distance = BFS_Searching(edge_index, ends, d, n_length, record, out_type=mode)

        temp_result = {
            'graph': out_graph,
            'mapID': mapID,
            'mean_dist': mean_distance
        }
        dist_dir =  os.path.join(node_dir, f"dist_{d}.pt")
        torch.save(temp_result, dist_dir)

        out_record.append(d)
        del temp_result

    return

def search_sub(edge_index, n_length, args, cell_id, save_dir):

    edge_index = edge_index.long()
    num_nodes = len(n_length)
    mode = args['mode']
    distance_list = args['distance']

    base_temp_dir = os.path.join(save_dir, "temp_processing")
    if cell_id:
        temp_dir = os.path.join(base_temp_dir,str(cell_id))
    else:
        temp_dir = os.path.join(base_temp_dir, "default")
    os.makedirs(temp_dir, exist_ok=True)

    shutil.rmtree(temp_dir)

    process_func = partial(process_single_node,
                         edge_index=edge_index,
                         n_length=n_length,
                         distance_list=distance_list,
                         mode=mode,
                         temp_dir=temp_dir)

    num_workers = args.get('num_workers') or mp.cpu_count()
    if num_workers == 1:
        for n in range(num_nodes):
            process_func(n)
    else:
        with mp.Pool(num_workers) as pool:
            pool.map(process_func, range(num_nodes))

    node = dict()
    for n in range(num_nodes):
        node[n] = {}
        node_dir = os.path.join(temp_dir, f"node_{n}")

        for d in distance_list:
            temp_result = torch.load(os.path.join(node_dir, f"dist_{d}.pt"))
            node[n][d] = temp_result

    shutil.rmtree(temp_dir)

    return node

def search_node(edge_index, n_length, args):

    num_nodes = len(n_length)
    mode = args['mode']
    distance_list = args['distance']
    node = dict()
    out_graph = torch.zeros(len(distance_list), num_nodes, num_nodes)

    for n in range(num_nodes):
        out = dict()
        for idx, d in enumerate(distance_list):
            if out.__len__() == 0:
                out_nodes, record, ends, nodeIDs, _ = BFS_Searching(edge_index, [n], d, n_length, out_type=mode)
                out_graph[idx][n] = out_nodes
                out[d] = nodeIDs
            else:
                out_nodes, record, ends, nodeIDs, _ = BFS_Searching(edge_index, ends, d, n_length, record, out_type=mode)
                out_graph[idx][n] = out_nodes
                out[d] = nodeIDs
        node[n] = out

    res = {"adj": out_graph, "adj_dict": node}
    return res

def node_searching(edge_index, n_length, args, cell_id, save_dir):

    mode = args['mode']
    if mode == 'subgraph':
        return search_sub(edge_index, n_length, args, cell_id, save_dir)
    elif mode == 'nodegraph':
        return search_node(edge_index, n_length, args)
    else:
        print("Missing Key Values in args['mode']. Plz check its string")
        raise ValueError("Invalid mode")
