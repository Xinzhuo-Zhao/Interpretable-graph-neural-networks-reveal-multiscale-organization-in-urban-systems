# Interpretable graph neural networks reveal multiscale organization in urban systems

Implementation of the **Multilevel Receptive Field Graph Convolutional Network (MRF-GCN)** for **metropolitan identification from road-network patches**. MRF-GCN aggregates neighborhood features at different network-distance scales and combines them through a learnable scale-attention mechanism.

---

## Scope

This repository starts from **prepared road-network features**. It provides graph construction, distance-band segmentation, models, training and evaluation.

## Overview

Cities are complex systems in which diverse activities are organized across hierarchically nested spatial scales, yet resolving this structure remains essential and challenging for understanding urban function. We develop the Multilevel Receptive Field Graph Convolutional Network to reframe the scale problem from identifying a single optimal extent to learning how behaviorally defined spatial domains are composed at each location while preserving their semantic identities. Across ten metropolitan areas on six continents, metropolitan identification tests whether these composed domains capture distinctive cross-city organization. The model outputs scale-specific road-segment representations, proximal, neighborhood, and district attention weights, and metropolitan predictions for each sampled urban patch, with city-, function-, and position-level interpretations derived from the attention weights. Aggregated across cities, functions, and positions, these weights reveal systematic variation in urban scale organization: intermingled versus spatially layered city structures, universally constrained versus locally adaptive functional profiles, and positional gradients marked by structurally critical road segments.

### Key Features

- **Multi-Receptive Segmentation** — Nodes are grouped into hierarchical distance bands, capturing local, mid-range, and global structural patterns separately.
- **Distance-Aware Attention** — A learnable attention module with temperature-scaled distance decay weights the contribution of each receptive  level, followed by batch normalization and sigmoid gating.
- **Adaptive Learning Rate Scheduler** — A performance-triggered annealing strategy that monitors validation metrics and automatically reduces the learning rate when improvement stalls.
- **Loss Functions** — Includes focal loss.
- **Checkpoint & Resume** — Saves model and optimizer states, metrics history, and adaptive LR scheduler state for resuming training.

---

## Architecture

```
Input Graph (nodes, edges, distance segments)
        │
        ▼
┌─────────────────────────────────────────────┐
│  Seg_Differentiation_Graphpooling           │
│  ┌─────────┐  ┌─────────┐  ┌─────────┐     │
│  │ Ring 1   │  │ Ring 2   │  │ Ring 3   │    │
│  │ (500m)   │  │ (1000m)  │  │ (2000m)  │    │
│  │ GCN Pool │  │ GCN Pool │  │ GCN Pool │    │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘   │
│       │              │            │         │
│       ▼              ▼            ▼         │
│   Channel_1      Channel_2      Channel_3   │
└─────────────────────────────────────────────┘
        │              │              │
        ▼              ▼              ▼
┌─────────────────────────────────────────────┐
│  AttentionMechanism                         │
│  Distance decay → FC → LayerNorm → GELU    │
│  → BatchNorm → Learnable range scaling      │
│  → Sigmoid gating                           │
└──────────────────┬──────────────────────────┘
                   │
                   ▼
          Weighted aggregation
          (einsum: weights × channels)
                   │
                   ▼
        Mean pooling over nodes
                   │
                   ▼
     Classifier (Linear → ReLU → Dropout → Linear → Softmax)
                   │
                   ▼
            City prediction
```

---

## Project Structure

```text
MRFGCN/
  DataProcess/
    AdjSegment.py
    DatasetInitial.py
    DatasetGeneration.py
  Model/
    main.py
    TaskModel.py
    layers.py
    Dataloader.py
    EdgeTool.py
    loss.py
    adaptive_lr_scheduler.py
    lr_scheduler.py
requirements.txt
requirements-data.txt
README.md
LICENSE
```

## Models

| Model                      | Description                                                  |
| -------------------------- | ------------------------------------------------------------ |
| **MRFGCN_Model**           | Multi-Receptive Feature GCN with distance-segmented graph pooling and attention fusion |
| **Hierarchical_MLP_Model** | MLP-based variant using mean pooling instead of GCN within each distance ring |
| **GAT_Model**              | Graph Attention Network baseline                             |
| **GCN_Model**              | Standard 2-layer GCN baseline                                |
| **MLP_Model**              | Plain MLP baseline (ignores graph structure)                 |

`MRFGCN_Model`, `Hierarchical_MLP_Model`, `GCN_Model`, and `GAT_Model` use the same two-layer classification-head structure: Linear → ReLU → Dropout → Linear → Softmax. The input width matches each encoder's output dimension.

---

## Requirements

Use Python 3.10.18 with an NVIDIA GPU. The pinned training environment uses PyTorch 2.4.1, PyTorch Geometric 2.6.1, and CUDA 12.4. Install the dependencies in a dedicated environment from the repository root:

```bash
python -m pip install -r requirements.txt
```

The requirements file includes the official CUDA 12.4 package index and the PyTorch Geometric wheel index for PyTorch 2.4. For GeoJSON generation, install the additional dependencies:

```bash
python -m pip install -r requirements-data.txt
```

`requirements-data.txt` includes the training dependencies and adds GeoPandas, Pyogrio, and tqdm for GeoJSON generation.

## Generate distance segments

Prepare your own road samples and run this command from the repository root. Sample datasets are supplied separately.

```bash
python MRFGCN/DataProcess/DatasetGeneration.py --input-dir /path/to/prepared_roads --save-dir /path/to/output --country Country_A --city City_1 --features-json /path/to/features.json --workers 1
```

- `--input-dir` is the directory containing `.geojson` samples.
- `--save-dir` is the parent of `GeneDataset`; samples are saved under `GeneDataset/<country>/<city>`.
- `--features-json` contains an ordered list such as `["length", "activity"]`. If omitted, `DEFAULT_FEATURE_COLUMNS` in `DatasetGeneration.py` is used. Keep the same feature order across cities.
- `--distances` defaults to `500 1000 2000`. Thresholds must be positive and strictly increasing. The current model expects exactly three bands.
- `--workers 1` runs sequentially; omit it to use multiprocessing.
- Existing complete sample outputs are reused. Use a new output directory when changing features, distances or input data.

Each input row represents one road segment and must contain:

| Field                 | Meaning                                                      |
| --------------------- | ------------------------------------------------------------ |
| `Link_id`             | Unique, non-null road ID, for example `"L100315"`            |
| `Interested_link_set` | List of neighboring road IDs using the same ID type; IDs outside this sample are ignored |
| Feature columns       | Finite numeric values in the supplied feature order; values are not rescaled |
| `geometry`            | Road geometry in a projected CRS with metre units            |

Edges are made undirected by the graph builder. Distances are calculated from geometry lengths, independently of any `length` feature column. The source road length is included in path distance. With the default thresholds, bands are `d < 500`, `500 <= d < 1000`, and `1000 <= d < 2000`; distances exactly at a threshold belong to the next band.

For each source node and threshold, `seg` stores:

- `graph`: local edge indices, shape `[2, E]`; edgeless bands use shape `[0]`.
- `mapID`: local node index -> original feature-row index.
- `mean_dist`: mean source-to-node distance for that band; empty bands contain `NaN`, handled by the pooling layer.

## Dataset

Set training `root_dir` to `<save-dir>/GeneDataset`. The expected directory structure is:

```
GeneDataset/
├── Country_A/
│   ├── City_1/
│   │   ├── x/
│   │   ├── edge_index/
│   │   ├── seg/
│   │   └── SelectNid/
│   ├── City_2/
│   │   └── ...
├── Country_B/
│   └── ...
```

Each sample represents a subgraph of a city's road network. Node features, edge connectivity, and multi-receptive  segmentation metadata are stored per sample.

---

## Usage

### Training

Edit the configuration dictionary in `MRFGCN/Model/main.py` to set your dataset path, available CUDA device, result directory and hyperparameters, then run:

```bash
cd MRFGCN/Model
python main.py
```

### Key Configuration Parameters

```python
arg = {
    'nhid': 128,
    'dist_segs': [500, 1000, 2000],
    'dropout': 0.3,
    'num_epochs': 200,
    'learning_rate': 0.001,
    'patience': 15,
    'train_ratio': 0.6,
    'val_ratio': 0.2,
    'batch_size': 1,
    'root_dir': '/path/to/output/GeneDataset',
    'device': 'cuda:0',
    'memory_filter': (20, 20000),
    'use_adaptive_lr': True,
    'warmup_epochs': 10,
    'annealing_trigger_patience': 3,
}
```

`memory_filter` sets the minimum and maximum number of selected nodes in `SelectNid` per sample.

### Resume from Checkpoint

Training automatically resumes if a `checkpoint_latest.pt` file is found in the model's result directory. Set `use_existing_split: True` to reuse an existing `dataset_split.csv`. For first-time generation of a split, set it to `False`. Keep the split fixed when resuming a checkpoint.

---

## Learning Rate Scheduling

Two scheduling modes are available:

**Fixed schedule** (`use_adaptive_lr: False`): the current training entry point is wired for `cosine`. Step and exponential helper classes remain in `lr_scheduler.py`, but require corresponding changes to the constructor arguments and plotting call in `main.py` before use.

**Adaptive schedule** (`use_adaptive_lr: True`):

- Warmup phase → constant base LR → performance-triggered annealing
- If validation metric stalls for `annealing_trigger_patience` epochs, LR drops to `base_lr × 0.1`

---

## Outputs

After training, each model produces the following in its result directory:

```
results_dir/
├── Model_Name/
│   ├── best_model.pt
│   ├── best_model_checkpoint.pt
│   ├── checkpoint_latest.pt
│   ├── final_results.json
│   ├── training_process.csv
│   ├── roc_curve.png
│   └── lr_schedule.png
├── Model_Name_training_process_*.csv
├── training_*_curves.png
├── final_results.csv
└── experiment_log_*.txt
```

`lr_schedule.png` is generated for the fixed cosine schedule. Each model's `training_process.csv` records per-epoch metrics, and the timestamped CSV in `results_dir` exports those records. `final_results.csv` summarizes results across models.

### Evaluation Metrics

- Accuracy and Macro Accuracy (per-class averaged)
- Precision, Recall, F1 (macro-averaged)
- ROC-AUC (per-class and micro-averaged)

---

## Citation

If you use this code in your research, please cite:

```bibtex
@misc{zhao_mrfgcn,
  author={Zhao, Xinzhuo and Xu, Jintu and Jia, Yuheng and Duan, Jin},
  title={Interpretable graph neural networks reveal multiscale organization in urban systems}
}
```

---

## License

This project is licensed under the Apache License 2.0 — see the [LICENSE](LICENSE) file for details.
