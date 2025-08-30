# src/datasets.py
import torch
from torch_geometric.datasets import Planetoid, Amazon, CitationFull
from torch_geometric.loader import NeighborSampler

def load_dataset(name: str, root: str = "data", device="cpu"):
    """
    Load and return a graph dataset for transductive or inductive settings.
    
    Args:
        name (str): dataset name. Options: ["Cora", "CiteSeer", "PubMed", "Amazon-Photo", "Amazon-Computers", "DBLP"]
        root (str): path to dataset storage
        device (str): 'cpu' or 'cuda'

    Returns:
        data (torch_geometric.data.Data): graph object
        dataset (torch_geometric.data.Dataset): wrapper with metadata
    """
    name = name.lower()

    if name in ["cora", "citeseer", "pubmed"]:
        dataset = Planetoid(root=f"{root}/{name}", name=name.capitalize())
        data = dataset[0].to(device)
        return data, dataset

    elif name in ["amazon-photo", "amazon-computers"]:
        sub = "Photo" if "photo" in name else "Computers"
        dataset = Amazon(root=f"{root}/{name}", name=sub)
        data = dataset[0].to(device)
        return data, dataset

    elif name == "dblp":
        dataset = CitationFull(root=f"{root}/dblp", name="dblp")
        data = dataset[0].to(device)
        return data, dataset

    else:
        raise ValueError(f"Unknown dataset {name}")
