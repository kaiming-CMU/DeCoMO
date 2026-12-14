from itertools import combinations

import torch
from torch.nn import functional as F

from transport import prototype_cost, sinkhorn_divergence


def semantic_loss(common):
    instances = common[0].sum() * 0.0
    classes = common[0].sum() * 0.0
    for left, right in combinations(common, 2):
        samples = F.normalize(left, dim=1) @ F.normalize(right, dim=1).t() / 0.2
        sample_ids = torch.arange(left.size(0), device=left.device)
        instances = instances + F.cross_entropy(samples, sample_ids, reduction='sum')
        instances = instances + F.cross_entropy(samples.t(), sample_ids, reduction='sum')

        categories = F.normalize(left.t(), dim=1) @ F.normalize(right.t(), dim=1).t() / 0.5
        class_ids = torch.arange(left.size(1), device=left.device)
        classes = classes + F.cross_entropy(categories, class_ids, reduction='sum')
        classes = classes + F.cross_entropy(categories.t(), class_ids, reduction='sum')
    return instances + classes


@torch.no_grad()
def neighborhood_union(specific):
    n = specific[0].size(0)
    edges = torch.zeros((n, n), dtype=torch.bool, device=specific[0].device)
    for z in specific:
        normalized = F.normalize(z, dim=-1)
        similarity = normalized @ normalized.t()
        similarity.fill_diagonal_(-torch.inf)
        neighbors = similarity.topk(min(5, n - 1), dim=1).indices
        edges.scatter_(1, neighbors, True)
    return edges


def adjacency_loss(specific, common):
    edges = neighborhood_union(specific)
    diagonal = torch.eye(edges.size(0), device=edges.device, dtype=torch.bool)
    loss = specific[0].sum() * 0.0
    for z, c in zip(specific, common):
        labels = c.argmax(dim=-1)
        positives = edges & labels[:, None].eq(labels[None, :])
        normalized = F.normalize(z, dim=-1)
        logits = (normalized @ normalized.t()) / 0.2
        log_prob = F.log_softmax(logits.masked_fill(diagonal, -torch.inf), dim=1)
        loss = loss - log_prob[positives].sum()
    return loss


def clustering_loss(model, q, common, alpha):
    target = model.target_distribution(q).detach()
    cost = prototype_cost(model.cluster_prototypes)
    targets = target.repeat(len(common) + 1, 1)
    predictions = torch.cat([q, *common], dim=0)
    divergence = sinkhorn_divergence(targets, predictions, cost)
    components = divergence.view(len(common) + 1, q.size(0)).sum(dim=1)
    return components[0] + alpha * components[1:].sum() / len(common)


def objective(model, views, joint, lambda1, lambda2, lambda3, alpha):
    decoded, common, specific, q = model(views, joint=joint)
    reconstruction = sum(F.mse_loss(y, x, reduction='sum') for y, x in zip(decoded, views))
    adjacency = adjacency_loss(specific, common)
    semantics = semantic_loss(common)
    clustering = clustering_loss(model, q, common, alpha) if joint else reconstruction.new_zeros(())
    return reconstruction + lambda1 * adjacency + lambda2 * semantics + lambda3 * clustering
