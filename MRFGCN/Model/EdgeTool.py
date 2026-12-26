import torch

def filter_edges_vectorized(edge_index, node_list):

    if isinstance(node_list, list):
        node_tensor = torch.tensor(node_list, device=edge_index.device)
    else:
        node_tensor = node_list.to(edge_index.device)

    max_node_id = max(edge_index.max().item(), node_tensor.max().item()) + 1
    node_mask = torch.zeros(max_node_id, dtype=torch.bool, device=edge_index.device)
    node_mask[node_tensor] = True

    src_valid = node_mask[edge_index[0]]
    dst_valid = node_mask[edge_index[1]]
    edge_mask = src_valid & dst_valid

    filtered_edge_index = edge_index[:, edge_mask]
    return filtered_edge_index

def filter_and_remap_edges(edge_index, node_list):

    filtered_edge_index = filter_edges_vectorized(edge_index, node_list)

    old_to_new = {old_id: new_id for new_id, old_id in enumerate(node_list)}
    new_to_old = list(node_list)

    max_node_id = max(max(node_list), filtered_edge_index.max().item()) + 1
    mapping_tensor = torch.full((max_node_id,), -1, dtype=torch.long, device=edge_index.device)

    for old_id, new_id in old_to_new.items():
        mapping_tensor[old_id] = new_id

    remapped_edge_index = filtered_edge_index.clone()
    remapped_edge_index[0] = mapping_tensor[filtered_edge_index[0]]
    remapped_edge_index[1] = mapping_tensor[filtered_edge_index[1]]

    return remapped_edge_index, old_to_new, new_to_old
