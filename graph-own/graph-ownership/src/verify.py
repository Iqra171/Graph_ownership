# src/verify.py
import torch
import torch.nn.functional as F

from src.models import GCN, GraphSAGE
from src.train_ownership import posterior_distances, OwnershipMLP


def load_model_for_verify(ckpt_path, dataset, device):
    """Load either GCN or GraphSAGE depending on checkpoint metadata."""
    # Force full pickle loading (needed for older checkpoints)
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)

    # try different keys
    state = checkpoint.get("state_dict", checkpoint.get("model_state", checkpoint))

    model_type = checkpoint.get("model_type", "GCN")
    in_dim = checkpoint.get("in_channels", dataset.num_features)
    hid_dim = checkpoint.get("hidden", 64)
    out_dim = checkpoint.get("out_channels", dataset.num_classes)

    if model_type == "GCN":
        model = GCN(in_dim, hid_dim, out_dim).to(device)
    elif model_type == "GraphSAGE":
        model = GraphSAGE(in_dim, hid_dim, out_dim).to(device)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    # allow non-matching keys without crash
    model.load_state_dict(state, strict=False)
    model.eval()
    return model



def verify_candidate(candidate_ckpt, target_ckpt, ownership_ckpt,
                     dataset_name='Cora', device='cuda'):
    """
    Verify whether a candidate model was extracted from the target model.
    Returns: (is_extracted: bool, vote_ratio: float)
    """
    from torch_geometric.datasets import Planetoid

    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    dataset = Planetoid(root=f'data/{dataset_name}', name=dataset_name)
    data = dataset[0].to(device)

    # Load target and candidate with flexible loader
    target = load_model_for_verify(target_ckpt, dataset, device)
    candidate = load_model_for_verify(candidate_ckpt, dataset, device)

    with torch.no_grad():
        p_t = F.softmax(target(data.x, data.edge_index), dim=1).cpu()
        p_c = F.softmax(candidate(data.x, data.edge_index), dim=1).cpu()

    # Build features
    feats = posterior_distances(p_t, p_c).to(device)

    # Load ownership classifier
    clf_state = torch.load(ownership_ckpt, map_location=device)
    clf = OwnershipMLP(in_dim=feats.size(1)).to(device)
    clf.load_state_dict(clf_state, strict=False)
    clf.eval()

    with torch.no_grad():
        logits = clf(feats)
        preds = logits.argmax(dim=1).cpu()

    vote_ratio = preds.float().mean().item()  # fraction predicted as 'extracted'
    is_extracted = vote_ratio > 0.5
    return is_extracted, vote_ratio
