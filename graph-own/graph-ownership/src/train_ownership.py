import os
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils import set_seed
from src.models import GCN, GraphSAGE
from torch_geometric.datasets import Planetoid


class OwnershipMLP(nn.Module):
    """Small MLP classifier to decide Independent (0) vs Extracted (1)."""
    def __init__(self, in_dim, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, max(16, hidden // 2)),
            nn.ReLU(),
            nn.Linear(max(16, hidden // 2), 2)
        )

    def forward(self, x):
        return self.net(x)


def posterior_distances(p_t: torch.Tensor, p_c: torch.Tensor):
    """Compute L1, L2, KL divergence between target and candidate posteriors.

    Args:
        p_t: (N, C) target posteriors (probabilities)
        p_c: (N, C) candidate posteriors (probabilities)

    Returns:
        (N, 3) tensor of [L1, L2, KL] per node
    """
    eps = 1e-12
    p_t = p_t + eps
    p_c = p_c + eps
    l1 = torch.sum(torch.abs(p_t - p_c), dim=1, keepdim=True)
    l2 = torch.sqrt(torch.sum((p_t - p_c) ** 2, dim=1, keepdim=True))
    kl = torch.sum(p_t * torch.log(p_t / p_c), dim=1, keepdim=True)
    return torch.cat([l1, l2, kl], dim=1)


def _safe_torch_load(path: str, map_location=None):
    """Load checkpoint with backward-compatible options for PyTorch 2.6+.

    Tries weights_only=False to allow loading full pickled checkpoints saved by older
    training scripts. Only use this when the checkpoint is from a trusted source.
    """
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        # Older torch versions don't have weights_only arg
        return torch.load(path, map_location=map_location)


def load_model(ckpt_path: str, dataset_name: str, device: str):
    """Load a saved checkpoint into the appropriate model (GCN or GraphSAGE).

    This function attempts to be flexible:
    - If the checkpoint contains metadata keys ("model_type", "hidden"), it will
      use them. If not, it infers input/output dims from the dataset.
    - Uses strict=False when loading state_dict to allow minor key mismatches
      (useful when comparing different but related architectures).

    Args:
        ckpt_path: path to checkpoint file (state_dict or dict)
        dataset_name: name for Planetoid (Cora/CiteSeer/PubMed)
        device: torch device string (e.g. 'cuda' or 'cpu')

    Returns:
        model: instantiated torch.nn.Module in eval() mode
    """
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    # load checkpoint (be permissive for old pickled checkpoints)
    checkpoint = _safe_torch_load(ckpt_path, map_location=device)

    # allow both pure state_dict files and dict-style checkpoints
    state = checkpoint.get("state_dict", checkpoint) if isinstance(checkpoint, dict) else checkpoint

    # model type metadata if available
    model_type = checkpoint.get("model_type", None) if isinstance(checkpoint, dict) else None

    # infer dataset dims
    dataset = Planetoid(root=f'./data/{dataset_name}', name=dataset_name)
    in_dim = getattr(dataset, 'num_node_features', None)
    out_dim = getattr(dataset, 'num_classes', None)

    # fallback hidden size
    hid_dim = None
    if isinstance(checkpoint, dict):
        hid_dim = checkpoint.get("hidden", None)
    if hid_dim is None:
        hid_dim = 64

    # if model_type is not present, try to guess from state keys
    if model_type is None and isinstance(state, dict):
        # GraphSAGE layers usually contain 'lin_l' or 'lin_r' in key names
        keys = list(state.keys())
        if any('lin_l' in k or 'lin_r' in k for k in keys):
            model_type = 'GraphSAGE'
        else:
            model_type = 'GCN'

    # instantiate model
    if model_type == 'GCN':
        if in_dim is None or out_dim is None:
            raise RuntimeError('Failed to infer dataset dimensions for GCN; please provide dataset files under ./data/{dataset_name}')
        model = GCN(in_dim, hid_dim, out_dim).to(device)
    elif model_type == 'GraphSAGE':
        if in_dim is None or out_dim is None:
            raise RuntimeError('Failed to infer dataset dimensions for GraphSAGE; please provide dataset files under ./data/{dataset_name}')
        model = GraphSAGE(in_dim, hid_dim, out_dim).to(device)
    else:
        raise ValueError(f"Unknown model_type in checkpoint or heuristics: {model_type}")

    # load weights permissively
    try:
        model.load_state_dict(state, strict=False)
    except Exception as e:
        # rethrow with additional context
        raise RuntimeError(f"Failed to load state_dict into {model_type} model: {e}") from e

    model.eval()
    return model


def get_features(candidate_model: torch.nn.Module, target_model: torch.nn.Module, dataset_name: str, device: str):
    """Extract a fixed-length feature vector comparing candidate to target.

    Currently returns mean(L1), mean(L2), mean(KL) distances across nodes.

    Args:
        candidate_model: model to be tested
        target_model: the reference target model
        dataset_name: planetoid dataset name
        device: torch device string

    Returns:
        feature tensor of shape (3,) on CPU
    """
    dataset = Planetoid(root=f'./data/{dataset_name}', name=dataset_name)
    data = dataset[0].to(device)

    candidate_model.eval()
    target_model.eval()

    with torch.no_grad():
        logits_c = candidate_model(data.x, data.edge_index)
        logits_t = target_model(data.x, data.edge_index)

        p_c = F.softmax(logits_c, dim=1)
        p_t = F.softmax(logits_t, dim=1)

        dists = posterior_distances(p_t, p_c)  # (N, 3)

        feat = dists.mean(dim=0).cpu()  # (3,)

    return feat


def build_ownership_dataset(target_ckpt, independent_ckpts, shadow_ckpts, dataset_name, device):
    """Build X (features) and y (labels) for the ownership classifier.

    Labels: independent -> 0, shadow/extracted -> 1

    Args:
        target_ckpt: path to target checkpoint
        independent_ckpts: list of paths to independent (clean) model checkpoints
        shadow_ckpts: list of paths to shadow/surrogate model checkpoints
        dataset_name: Planetoid dataset name
        device: device string like 'cuda' or 'cpu'

    Returns:
        X: torch.FloatTensor of shape (num_models, feat_dim)
        y: torch.LongTensor of shape (num_models,)
    """
    device = torch.device(device if torch.cuda.is_available() else 'cpu')

    # load the target once
    target_model = load_model(target_ckpt, dataset_name, device)

    features = []
    labels = []

    # helper to load candidate, compute features, append
    def process_ckpt(ckpt_path, label):
        model = load_model(ckpt_path, dataset_name, device)
        feat = get_features(model, target_model, dataset_name, device)
        features.append(feat)
        labels.append(label)

    for ckpt in independent_ckpts:
        process_ckpt(ckpt, 0)

    for ckpt in shadow_ckpts:
        process_ckpt(ckpt, 1)

    if len(features) == 0:
        raise RuntimeError('No checkpoints provided to build ownership dataset')

    X = torch.stack(features)  # (M, feat_dim)
    y = torch.tensor(labels, dtype=torch.long)

    return X, y


def train_ownership(X, y, epochs=200, lr=1e-3, seed=0, device='cuda'):
    """Train the ownership MLP on features X,y and save a checkpoint.

    Returns path to saved ownership classifier checkpoint.
    """
    set_seed(seed)
    device = torch.device(device if torch.cuda.is_available() else 'cpu')

    X = X.to(device)
    y = y.to(device)

    in_dim = X.size(1)
    model = OwnershipMLP(in_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    for epoch in range(1, epochs + 1):
        model.train()
        logits = model(X)
        loss = F.cross_entropy(logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()

        if epoch % 50 == 0 or epoch == 1:
            with torch.no_grad():
                preds = logits.argmax(dim=1)
                acc = (preds == y).float().mean().item()
            print(f'[ownership] Epoch {epoch:03d} loss={loss.item():.4f} acc={acc:.4f}')

    os.makedirs('ckpt', exist_ok=True)
    path = 'ckpt/ownership_mlp.pt'
    torch.save({
        'state_dict': model.state_dict(),
        'in_dim': in_dim,
    }, path)
    print('Saved ownership classifier to', path)
    return path
