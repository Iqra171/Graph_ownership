# src/train_target.py
import os
import torch
import torch.nn.functional as F
from torch.optim import Adam
from torch_geometric.datasets import Planetoid

from src.models import GCN
from src.utils import set_seed, make_feature_mask, apply_mask_features


def train_masked_target(dataset_name='Cora',
                        mask_ratio=0.12,
                        hidden=64,
                        epochs=200,
                        lr=0.01,
                        weight_decay=5e-4,
                        seed=0,
                        device='cuda'):
    """
    Train a target GNN on Planetoid datasets with feature masking.
    Returns the checkpoint path saved under ckpt/{dataset_name}_masked_target.pt
    """
    set_seed(seed)
    device = torch.device(device if torch.cuda.is_available() else 'cpu')

    dataset = Planetoid(root=f'data/{dataset_name}', name=dataset_name)
    data = dataset[0].to(device)

    num_features = dataset.num_features
    num_classes = dataset.num_classes

    # Create and apply feature mask
    mask, mask_idx = make_feature_mask(num_features, mask_ratio, seed=seed, device=device)
    x_masked = apply_mask_features(data.x, mask, mode='zero')

    model = GCN(in_channels=num_features, hidden=hidden, out_channels=num_classes).to(device)
    opt = Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val = 0.0
    os.makedirs('ckpt', exist_ok=True)
    ckpt_path = f'ckpt/{dataset_name}_masked_target.pt'

    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        logits = model(x_masked, data.edge_index)
        loss = F.cross_entropy(logits[data.train_mask], data.y[data.train_mask])
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            logits_eval = model(x_masked, data.edge_index)
            pred = logits_eval.argmax(dim=1)
            val_acc = (pred[data.val_mask] == data.y[data.val_mask]).float().mean().item()
            test_acc = (pred[data.test_mask] == data.y[data.test_mask]).float().mean().item()

        if val_acc > best_val:
            best_val = val_acc
            torch.save({'model_state': model.state_dict(),
                        'mask_idx': mask_idx,
                        'mask': mask.cpu()}, ckpt_path)

        if epoch % 50 == 0 or epoch == 1:
            print(f"[target:{dataset_name}] Epoch {epoch:03d} loss={loss.item():.4f} val_acc={val_acc:.4f} test_acc={test_acc:.4f}")

    print('Saved ckpt to', ckpt_path)
    return ckpt_path


if __name__ == '__main__':
    # quick local test run (short)
    train_masked_target(dataset_name='Cora', mask_ratio=0.12, hidden=64, epochs=50, seed=0, device='cpu')
