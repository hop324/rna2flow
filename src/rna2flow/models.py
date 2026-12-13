import torch
import torch.nn as nn


def mlp(sizes, dropout=0.0, last_act=False):
    layers = []
    for i, (in_features, out_features) in enumerate(zip(sizes, sizes[1:])):
        layers.append(nn.Linear(in_features, out_features))
        if i < len(sizes) - 2 or last_act:
            layers += [nn.LayerNorm(out_features), nn.GELU()]
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
    return nn.Sequential(*layers)


class RNA2Flow(nn.Module):
    """Conditional generator: RNA cell -> latent (+ noise) -> flow marker profile."""

    def __init__(
        self,
        n_genes,
        n_markers,
        latent_dim=32,
        noise_dim=8,
        hidden=(512, 256),
        dropout=0.1,
    ):
        super().__init__()
        self.noise_dim = noise_dim
        self.encoder = mlp([n_genes, *hidden, latent_dim], dropout)
        self.decoder = mlp(
            [latent_dim + noise_dim, *reversed(hidden), n_markers], dropout
        )

    def encode(self, x):
        return self.encoder(x)

    def forward(self, x, n_draws=1):
        z = self.encode(x)
        if n_draws > 1:
            z = z.repeat_interleave(n_draws, dim=0)
        noise = torch.randn(len(z), self.noise_dim, dtype=z.dtype, device=z.device)
        return self.decoder(torch.cat([z, noise], dim=1))


class PCALinearFlow(nn.Module):
    """Deterministic affine cell generator with a frozen training-only PCA.

    Only ``linear`` is trained. PCA projection and PC standardization are fixed
    buffers, so the complete map from log-normalized RNA to flow is affine.
    """

    def __init__(self, n_genes, n_components, n_markers):
        super().__init__()
        self.register_buffer("rna_center", torch.zeros(n_genes))
        self.register_buffer("components", torch.zeros(n_components, n_genes))
        self.register_buffer("pc_center", torch.zeros(n_components))
        self.register_buffer("pc_scale", torch.ones(n_components))
        self.linear = nn.Linear(n_components, n_markers)

    def set_projection(self, pca, scaler):
        n = self.components.shape[0]
        with torch.no_grad():
            self.rna_center.copy_(torch.as_tensor(pca.mean_))
            self.components.copy_(torch.as_tensor(pca.components_[:n]))
            self.pc_center.copy_(torch.as_tensor(scaler.mean_[:n]))
            self.pc_scale.copy_(torch.as_tensor(scaler.scale_[:n]))

    def forward(self, x):
        scores = (x - self.rna_center) @ self.components.T
        return self.linear((scores - self.pc_center) / self.pc_scale)


class FlowClassifier(nn.Module):
    """Sample-level classifier: per-cell MLP, mean-pool over cells, MLP head.
    Pooling lets it pick up on composition, which is where most of the age signal is."""

    def __init__(self, n_markers, n_classes, hidden=(128, 64), dropout=0.2):
        super().__init__()
        self.cell = mlp([n_markers, *hidden], dropout, last_act=True)
        self.head = mlp([hidden[-1], hidden[-1], n_classes], dropout)

    def forward(self, cells):
        return self.head(self.cell(cells).mean(0))

    @torch.no_grad()
    def predict_sample(self, cells):
        return self.forward(cells).softmax(-1)
