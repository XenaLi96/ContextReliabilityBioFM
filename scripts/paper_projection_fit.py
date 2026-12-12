"""Fast, matched frozen-head fits for the paper projection transfer check."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from sklearn.preprocessing import LabelEncoder

import train_support_calibrated_interventions as tr


def orders(n, batch_size, seed, epochs):
    order = np.random.default_rng(seed).permutation(n)
    for _ in range(epochs):
        # DataLoader draws a worker base seed even with zero workers.
        torch.empty((), dtype=torch.int64).random_()
        shuffle_seed = int(torch.empty((), dtype=torch.int64).random_().item())
        shuffled = order[torch.randperm(n, generator=torch.Generator().manual_seed(shuffle_seed)).numpy()]
        for i in range(0, n, batch_size):
            yield shuffled[i:i + batch_size]


def fixed_regularizer(logits, z, loss, label, context, gate, weights, args, legacy):
    """Masked vectorization of the paper regularizers."""
    if legacy:
        gate = gate | (gate.sum() < 2)
    g = gate.to(z.dtype)
    y, c = label.argmax(1), context.argmax(1)
    group = (label.unsqueeze(2) * context.unsqueeze(1)).flatten(1) * g[:, None]
    count = group.sum(dim=0)
    k = count.clamp_min(1)
    means = group.T @ loss / k
    valid = count.gt(0).to(z.dtype)
    avg = (means * valid).sum() / valid.sum().clamp_min(1)
    fair = ((means - avg).square() * valid).sum() / valid.sum().clamp_min(1)
    classes, domains = label.shape[1], context.shape[1]

    def deviation(stat, mask, avg_features=False):
        ok = mask.view(classes, domains, 1).to(z.dtype)
        v = stat.reshape(classes, domains, -1)
        n = ok.sum(dim=1, keepdim=True)
        center = (v * ok).sum(dim=1, keepdim=True) / n.clamp_min(1)
        diff = v - (center.detach() if avg_features else center)
        error = (diff.square() * ok).sum(dim=(1, 2)) / n.flatten().clamp_min(1)
        valid = n.flatten().ge(2).to(z.dtype)
        return (error * valid).sum() / valid.sum().clamp_min(1) / (v.shape[-1] if avg_features else 1)

    centers = (group.T @ z) / k[:, None]
    align = deviation(centers, count.ge(2))
    # One covariance per group, excluding unsupported cells.
    centered = z - centers[y * domains + c]
    grouped = group.T[:, :, None] * centered[None, :, :]
    cov = (grouped.transpose(1, 2) @ centered) / (count - 1).clamp_min(1)[:, None, None]
    coral = deviation(cov, count.ge(3), True)

    same = y[:, None] == y[None, :]
    pair = same & (c[:, None] != c[None, :]) & gate[:, None] & gate[None, :]
    anchor = pair.any(dim=1)
    probs = logits.softmax(dim=1)
    right = pair.to(torch.int32).argmax(dim=1)
    sq = (probs - probs[right]).square().mean(dim=1)
    mask = label * anchor[:, None]
    valid = mask.sum(dim=0)
    cons = ((mask.T @ sq) / valid.clamp_min(1)).sum() / valid.gt(0).sum().clamp_min(1)
    normed = nn.functional.normalize(z, dim=1)
    scores = (normed @ normed.T) / args.temperature
    scores = scores - scores.masked_fill(~gate[None, :], -1e6).max(1, keepdim=True).values.detach()
    scores = scores.masked_fill(~gate[None, :], -1e6)
    nonself = ~torch.eye(len(z), device=z.device, dtype=torch.bool)
    log_prob = scores - (scores.exp() * nonself).sum(dim=1, keepdim=True).clamp_min(1e-8).log()
    pos = (log_prob * pair).sum(dim=1) / pair.sum(dim=1).clamp_min(1)
    supcon = -pos.sum() / anchor.sum().clamp_min(1) * gate.sum().ge(3)
    return (weights["fair"] * fair + weights["supcon"] * supcon
            + weights["consistency"] * cons + weights["cond_mmd"] * align
            + weights["cond_coral"] * coral)


def train(a, b, meta, axis, method, seed, args, legacy):
    """Use a fixed recipe on identical archived row order, without per-cell collation."""
    if method not in ("erm_mlp", "label_context_reweight", "sca_lite"):
        raise ValueError(method)
    torch.manual_seed(seed)
    enc = LabelEncoder()
    y = enc.fit_transform(meta.label.to_numpy(str))
    c = LabelEncoder().fit_transform(meta[axis].to_numpy(str))
    donors = meta.donor_id.to_numpy()
    n, k = len(enc.classes_), int(c.max() + 1)
    model = tr.ProjectorHead(a.shape[1], args.hidden_dim, args.proj_dim, n, k, args.dropout).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
                                  capturable=True, fused=True)
    weights = tr.method_weights(method, args)
    sample = tr.supervised_sample_weights(method, y, c, args, donor_train=donors)
    tensors = [a, y, sample]
    if method == "sca_lite":
        gate = tr.support_eligible_mask(y, c, args.sabca_min_group_size, donors, args.support_min_donors)
        tensors.extend([np.eye(n, dtype=np.float32)[y], np.eye(k, dtype=np.float32)[c], gate])
    arrays = [torch.as_tensor(t, device=args.device) for t in tensors]
    batches = list(orders(len(a), args.batch_size, seed, args.epochs))
    indices = torch.as_tensor(np.concatenate(batches), device=args.device).split([len(t) for t in batches])
    model.train()
    def step(idx):
        x, label, weight, *groups = [t.index_select(0, idx) for t in arrays]
        logits, _, z = model(x)
        ce = nn.functional.cross_entropy(logits, label, reduction="none")
        loss = (ce * weight).sum() / weight.sum().clamp_min(1e-8)
        if method == "sca_lite":
            loss = loss + fixed_regularizer(logits, z, ce, *groups, weights, args, legacy)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    # Capture the full-size step after three actual warm-up updates. Capture
    # records operations but does not execute them; replay once per batch.
    graph = None
    buf = indices[0].clone()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for i, idx in enumerate(indices):
            if i < 3 or len(idx) != args.batch_size:
                step(idx)
                continue
            if graph is None:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    step(buf)
            buf.copy_(idx)
            graph.replay()
    torch.cuda.current_stream().wait_stream(stream)
    assert optimizer.state[next(model.parameters())]["step"].item() == len(indices)
    assert all(torch.isfinite(p).all().item() for p in model.parameters())
    model.eval()
    return tr.predict_model_labels(model, b, args.batch_size, args.device, enc)
