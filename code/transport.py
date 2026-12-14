import torch

OT_EPSILON = 0.1
OT_MAX_ITERATIONS = 200
OT_NEWTON_ITERATIONS = 100
OT_TOLERANCE = 1e-8
PROBABILITY_FLOOR = 1e-12


def prototype_cost(prototypes):
    if prototypes.ndim != 2 or prototypes.size(0) < 1:
        raise ValueError('Cluster prototypes must have shape (K, D), with K >= 1.')
    with torch.no_grad():
        centers = prototypes.detach()
        if centers.dtype in (torch.float16, torch.bfloat16):
            centers = centers.float()
        if not torch.isfinite(centers).all():
            raise ValueError('Cluster prototypes must be finite.')
        cost = (centers[:, None, :] - centers[None, :, :]).square().sum(dim=-1)
        if cost.size(0) == 1:
            return cost
        off_diagonal = ~torch.eye(cost.size(0), device=cost.device, dtype=torch.bool)
        scale = cost[off_diagonal].mean()
        if not torch.isfinite(scale) or scale <= 0:
            raise ValueError('OT geometry is undefined: all cluster prototypes coincide.')
        return cost / scale


def _prepare(a, b, cost):
    if a.ndim != 2 or b.shape != a.shape or a.size(0) < 1 or a.size(1) < 1:
        raise ValueError('OT marginals must have the same nonempty (batch, K) shape.')
    if cost.shape != (a.size(1), a.size(1)):
        raise ValueError('OT cost must have shape (K, K).')
    if a.device != b.device or a.device != cost.device:
        raise ValueError('OT marginals and cost must be on the same device.')
    if not a.is_floating_point() or not b.is_floating_point():
        raise ValueError('OT marginals must be floating-point probabilities.')
    a, b = a.double(), b.double()
    cost = cost.detach().double()
    if not torch.isfinite(cost).all() or (cost < 0).any():
        raise ValueError('OT cost must be finite and nonnegative.')
    for marginal in (a, b):
        if not torch.isfinite(marginal).all() or (marginal < 0).any():
            raise ValueError('OT marginals must be finite and nonnegative.')
        if (marginal.sum(dim=-1) <= 0).any():
            raise ValueError('Each OT marginal must have positive total mass.')
    a = a.clamp_min(PROBABILITY_FLOOR)
    b = b.clamp_min(PROBABILITY_FLOOR)
    return (a / a.sum(dim=-1, keepdim=True),
            b / b.sum(dim=-1, keepdim=True), cost)


def _newton_polish(a, b, cost, g):
    epsilon = OT_EPSILON
    clusters = a.size(1)
    identity = torch.eye(clusters, dtype=a.dtype, device=a.device)
    gauge = torch.ones_like(identity) / clusters
    g = g - g.mean(dim=1, keepdim=True)
    for _ in range(OT_NEWTON_ITERATIONS):
        logits = (g[:, None, :] - cost[None, :, :]) / epsilon
        conditional = logits.softmax(dim=2)
        plan = a[:, :, None] * conditional
        columns = plan.sum(dim=1)
        gradient = columns - b
        if gradient.abs().max() <= OT_TOLERANCE:
            break
        hessian = (torch.diag_embed(columns) - conditional.transpose(1, 2) @ plan) / epsilon
        direction = torch.linalg.solve(hessian + gauge + 1e-12 * identity,
                                       -gradient.unsqueeze(-1)).squeeze(-1)
        direction -= direction.mean(dim=1, keepdim=True)
        direction *= (10 * epsilon / direction.abs().amax(dim=1, keepdim=True)
                      .clamp_min(10 * epsilon)).clamp_max(1)
        descent = (gradient * direction).sum(dim=1)
        objective = epsilon * (a * torch.logsumexp(logits, dim=2)).sum(dim=1) - (b * g).sum(dim=1)
        step = torch.ones_like(objective)
        accepted = gradient.abs().amax(dim=1) <= OT_TOLERANCE
        candidate = g.clone()
        for _ in range(40):
            trial = g + step[:, None] * direction
            trial_logits = (trial[:, None, :] - cost[None, :, :]) / epsilon
            value = (epsilon * (a * torch.logsumexp(trial_logits, dim=2)).sum(dim=1)
                     - (b * trial).sum(dim=1))
            sufficient = value <= objective + 1e-4 * step * descent + 1e-15
            newly_accepted = sufficient & ~accepted
            candidate[newly_accepted] = trial[newly_accepted]
            accepted |= sufficient
            if accepted.all():
                break
            step[~accepted] *= 0.5
        if not accepted.all():
            raise RuntimeError('Entropic OT dual line search failed to converge.')
        g = candidate
    f = epsilon * (a.log() - torch.logsumexp(
        (g[:, None, :] - cost[None, :, :]) / epsilon, dim=2))
    return f, g


def _solve_dual(a, b, cost, symmetric=False):
    epsilon = OT_EPSILON
    tolerance = OT_TOLERANCE
    with torch.no_grad():
        log_a, log_b = a.log(), b.log()
        f, g = 0.5 * epsilon * log_a, 0.5 * epsilon * log_b
        for iteration in range(OT_MAX_ITERATIONS):
            if symmetric:
                update = epsilon * (log_a - torch.logsumexp(
                    (f[:, None, :] - cost[None, :, :]) / epsilon, dim=2))
                f = 0.5 * (f + update)
                g = f
            else:
                f = epsilon * (log_a - torch.logsumexp(
                    (g[:, None, :] - cost[None, :, :]) / epsilon, dim=2))
                g = epsilon * (log_b - torch.logsumexp(
                    (f[:, :, None] - cost[None, :, :]) / epsilon, dim=1))

            if (iteration + 1) % 10 == 0 or iteration + 1 == OT_MAX_ITERATIONS:
                log_plan = (f[:, :, None] + g[:, None, :] - cost[None, :, :]) / epsilon
                row_mass = torch.logsumexp(log_plan, dim=2).exp()
                column_mass = torch.logsumexp(log_plan, dim=1).exp()
                error = torch.maximum((row_mass - a).abs().max(),
                                      (column_mass - b).abs().max())
                if error <= tolerance:
                    break
        else:
            residual = torch.maximum((row_mass - a).abs().amax(dim=1),
                                     (column_mass - b).abs().amax(dim=1))
            pending = residual > tolerance
            f, g = f.clone(), g.clone()
            f[pending], g[pending] = _newton_polish(a[pending], b[pending], cost, g[pending])
            log_plan = (f[:, :, None] + g[:, None, :] - cost[None, :, :]) / epsilon
            row_mass = torch.logsumexp(log_plan, dim=2).exp()
            column_mass = torch.logsumexp(log_plan, dim=1).exp()
            error = torch.maximum((row_mass - a).abs().max(),
                                  (column_mass - b).abs().max())
            if not torch.isfinite(error) or error > tolerance:
                raise RuntimeError('Entropic OT failed to converge; marginal residual {:.3g}.'.format(
                    error.item()))
        transported_mass = log_plan.exp().sum(dim=(1, 2))
    return f, g, transported_mass


def _regularized_ot_prepared(a, b, cost):
    symmetric = torch.equal(a, b) and torch.equal(cost, cost.t())
    f, g, mass = _solve_dual(a.detach(), b.detach(), cost, symmetric=symmetric)
    return (a * f).sum(dim=-1) + (b * g).sum(dim=-1) - OT_EPSILON * mass


def sinkhorn_divergence(a, b, cost):
    dtype = torch.promote_types(a.dtype, b.dtype)
    a, b, cost = _prepare(a, b, cost)
    cross = _regularized_ot_prepared(a, b, cost)
    self_a = _regularized_ot_prepared(a, a, cost)
    self_b = _regularized_ot_prepared(b, b, cost)
    return (cross - 0.5 * self_a - 0.5 * self_b).to(dtype)
