# src/extract_surrogates.py
import torch
import torch.nn.functional as F
from torch.optim import Adam
import os

from src.utils import set_seed
from src.models import GraphSAGE, GCN, GAT


def query_target_posteriors(target_ckpt, dataset_name='Cora', device='cuda'):
    """Load a target checkpoint and return soft labels (posteriors) for all nodes."""
    from torch_geometric.datasets import Planetoid

    device = torch.device(device if torch.cuda.is_available() else 'cpu')
    dataset = Planetoid(root=f'data/{dataset_name}', name=dataset_name)
    data = dataset[0].to(device)

    ckpt = torch.load(target_ckpt, map_location=device, weights_only=False)
    num_features = dataset.num_features
    num_classes = dataset.num_classes

    # Target is always a GCN in this demo
    model = GCN(in_channels=num_features, hidden=64, out_channels=num_classes).to(device)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    with torch.no_grad():
        logits = model(data.x, data.edge_index)
        probs = F.softmax(logits, dim=1).cpu()

    os.makedirs('exp', exist_ok=True)
    save_path = f'exp/{dataset_name}_queried.pt'
    torch.save({'probs': probs,
                'x': data.x.cpu(),
                'edge_index': data.edge_index.cpu(),
                'y': data.y.cpu()}, save_path)
    print('Saved queried dataset to', save_path)
    return save_path


def train_surrogate_from_queries(queried_path,
                                 model_type='GraphSAGE',
                                 epochs=200,
                                 lr=0.01,
                                 device='cuda',
                                 seed=0):
    """Train a surrogate model on queried posteriors (distillation)."""
    set_seed(seed)
    d = torch.load(queried_path)

    X = d['x'].to(device)
    edge_index = d['edge_index'].to(device)
    probs = d['probs'].to(device)
    y = d['y'].to(device)

    num_features = X.size(1)
    num_classes = probs.size(1)

    if model_type == 'GraphSAGE':
        model = GraphSAGE(in_channels=num_features, hidden=64, out_channels=num_classes).to(device)
    elif model_type == 'GCN':
        model = GCN(in_channels=num_features, hidden=64, out_channels=num_classes).to(device)
    else:
        model = GAT(in_channels=num_features, hidden=64, out_channels=num_classes).to(device)

    opt = Adam(model.parameters(), lr=lr, weight_decay=5e-4)

    for epoch in range(1, epochs + 1):
        model.train()
        logits = model(X, edge_index)
        logp = F.log_softmax(logits, dim=1)
        loss = F.kl_div(logp, probs, reduction='batchmean')
        opt.zero_grad()
        loss.backward()
        opt.step()

        if epoch % 50 == 0:
            with torch.no_grad():
                preds = logits.argmax(dim=1)
                acc = (preds == y).float().mean().item()
            print(f'[surrogate:{model_type}] Epoch {epoch:03d} loss={loss.item():.4f} acc_on_true_labels={acc:.4f}')

    os.makedirs('ckpt', exist_ok=True)
    s_path = queried_path.replace('.pt', f'_surrogate_{model_type}.pt')
    torch.save(model.state_dict(), s_path)
    print('Saved surrogate to', s_path)
    return s_path
