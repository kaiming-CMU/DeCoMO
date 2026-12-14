import torch
from torch import nn
from torch.nn import functional as F


EPS = 1e-12


def mlp(input_dim, hidden_dims, output_dim):
    layers = []
    for width in hidden_dims:
        layers.extend([nn.Linear(input_dim, width), nn.ReLU()])
        input_dim = width
    layers.append(nn.Linear(input_dim, output_dim))
    return nn.Sequential(*layers)


class DeCoMO(nn.Module):
    def __init__(self, view_dims, n_clusters, z_variables=10):
        super().__init__()
        self.view_num = len(view_dims)
        self.latent_disc_dim = n_clusters
        self.temperature = 0.67
        hidden = 256
        latent = n_clusters + z_variables

        self.encoders = nn.ModuleList()
        self.decoders = nn.ModuleList()
        for width in view_dims:
            self.encoders.append(mlp(width, (500, 500, 2000), hidden))
            self.decoders.append(mlp(latent, (2000, 500, 500), width))

        self.diff_attention = nn.ModuleList(
            nn.Sequential(nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 3 * hidden))
            for _ in view_dims
        )
        self.common_heads = nn.ModuleList(
            nn.Sequential(nn.Linear(hidden, n_clusters), nn.BatchNorm1d(n_clusters))
            for _ in view_dims
        )
        self.peculiar_mu_heads = nn.ModuleList(nn.Linear(hidden, z_variables) for _ in view_dims)
        self.peculiar_logvar_heads = nn.ModuleList(nn.Linear(hidden, z_variables) for _ in view_dims)
        self.quality_mlp = mlp(z_variables, (hidden,), 1)
        self.quality_mlp.append(nn.Sigmoid())
        self.z_to_c = mlp(z_variables, (hidden,), n_clusters)
        self.z_fuse_logit_scale = nn.Parameter(torch.tensor(-3.0))
        self.lambda_gate = nn.Parameter(torch.tensor(10.0))
        self.tau_gate = nn.Parameter(torch.tensor(0.7))
        self.z_residual = mlp(z_variables, (hidden,), z_variables)
        self.z_residual.append(nn.Tanh())
        self.res_alpha = nn.Parameter(torch.tensor(0.1))
        self.cluster_prototypes = nn.Parameter(torch.randn(n_clusters, latent))

    def encode(self, views):
        if len(views) != self.view_num:
            raise ValueError('Expected one input matrix per modality.')
        distributions = []
        for i, x in enumerate(views):
            if self.training:
                x = x + torch.randn_like(x) * 0.1
            h = self.encoders[i](x)
            reference, shared, private = self.diff_attention[i](h).chunk(3, dim=-1)
            logits = self.common_heads[i](torch.tanh(shared - reference))
            probabilities = F.softmax(logits / self.temperature, dim=1)
            private = torch.tanh(private - reference)
            mean = self.peculiar_mu_heads[i](private)
            logvar = self.peculiar_logvar_heads[i](private)
            distributions.append((probabilities, mean, logvar))

        common, specific = [], []
        for probabilities, mean, logvar in distributions:
            if self.training:
                gumbel = -torch.log(-torch.log(torch.rand_like(probabilities) + EPS) + EPS)
                logits = (torch.log(probabilities + EPS) + gumbel) / self.temperature
                common.append(F.softmax(logits, dim=1))
                std = torch.exp(0.5 * logvar)
                specific.append(mean + torch.randn_like(std) * std)
            else:
                one_hot = torch.zeros_like(probabilities)
                one_hot.scatter_(1, probabilities.argmax(dim=1, keepdim=True), 1)
                common.append(one_hot)
                specific.append(mean)
        return common, specific

    def fuse(self, common, specific):
        c_bar = torch.stack(common, dim=0).mean(dim=0)
        scores = torch.cat([self.quality_mlp(z) for z in specific], dim=-1)
        weights = F.softmax(scores, dim=-1)
        z_bar = torch.zeros_like(specific[0])
        for i, z in enumerate(specific):
            z_bar += weights[:, i:i + 1] * z
        safe = c_bar.clamp_min(EPS)
        entropy = -(safe * safe.log()).sum(dim=-1, keepdim=True)
        gamma = torch.sigmoid(self.lambda_gate * (entropy - self.tau_gate))
        return torch.cat([c_bar, gamma * z_bar], dim=-1)

    def embed(self, views):
        return self.fuse(*self.encode(views))

    def clustering(self, features):
        distances = ((features.unsqueeze(1) - self.cluster_prototypes.unsqueeze(0)) ** 2).sum(dim=-1)
        q = 1.0 / (1.0 + distances)
        return q / q.sum(dim=-1, keepdim=True)

    @staticmethod
    def target_distribution(q):
        p = q ** 2 / (q.sum(dim=0, keepdim=True) + EPS)
        return p / p.sum(dim=-1, keepdim=True)

    def _split(self, latents):
        k = self.latent_disc_dim
        return [h[:, :k] for h in latents], [h[:, k:] for h in latents]

    def forward(self, views, joint=False):
        common, specific = self.encode(views)
        latents = [torch.cat([c, z], dim=1) for c, z in zip(common, specific)]
        recons = [decoder(h) for decoder, h in zip(self.decoders, latents)]
        q = self.clustering(self.fuse(*self._split(latents))) if joint else None
        common, specific = self._split(latents)
        return recons, common, specific, q
