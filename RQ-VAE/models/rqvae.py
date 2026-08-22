import torch
from typing import List, NamedTuple
from torch import nn
from torch import Tensor
from torch.nn import functional as F
from enum import Enum
from einops import rearrange
from functools import cached_property

from modules.encoder import MLP
from modules.loss import CategoricalReconstructionLoss, ReconstructionLoss, QuantizeLoss
from modules.normalize import l2norm, L2Norm
from modules.gumbel import gumbel_softmax_sample
from modules.kmeans import kmeans_init_

class QuantizeForwardMode(Enum):
    GUMBEL_SOFTMAX = 1
    STE = 2
    ROTATION_TRICK = 3
    SINKHORN = 4

class QuantizeDistance(Enum):
    L2 = 1
    COSINE = 2

class QuantizeOutput(NamedTuple):
    embeddings: Tensor
    ids: Tensor
    loss: Tensor

def efficient_rotation_trick_transform(u, q, e):
    e = rearrange(e, "b d -> b 1 d")
    w = F.normalize(u + q, p=2, dim=1, eps=1e-6).detach()
    return (
        e -
        2 * (e @ rearrange(w, "b d -> b d 1") @ rearrange(w, "b d -> b 1 d")) +
        2 * (e @ rearrange(u, "b d -> b d 1").detach() @ rearrange(q, "b d -> b 1 d").detach())
    ).squeeze()

@torch.no_grad()
def _sinkhorn_knopp(
    cost: Tensor,
    row_marginals: Tensor,
    col_marginals: Tensor,
    eps: float = 0.05,
    max_iter: int = 50
) -> Tensor:
    K = torch.exp(-cost / eps)
    u = torch.ones_like(row_marginals)
    v = torch.ones_like(col_marginals)
    for _ in range(max_iter):
        u = row_marginals / (K @ v.unsqueeze(-1)).squeeze(-1).clamp(min=1e-8)
        v = col_marginals / (K.T @ u.unsqueeze(-1)).squeeze(-1).clamp(min=1e-8)
    P = u.unsqueeze(1) * K * v.unsqueeze(0)
    return P

class Quantize(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        n_embed: int,
        do_kmeans_init: bool = True,
        kmeans_iters: int = 100,
        dead_threshold: float = 0.01,
        reset_interval: int = 100,
        codebook_normalize: bool = False,
        sim_vq: bool = False,
        commitment_weight: float = 0.25,
        forward_mode: QuantizeForwardMode = QuantizeForwardMode.STE,
        distance_mode: QuantizeDistance = QuantizeDistance.L2,
        sk_epsilon: float = 0.003,
        sk_iters: int = 50
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.n_embed = n_embed
        self.embedding = nn.Embedding(n_embed, embed_dim)
        self.register_buffer("usage_count", torch.zeros(n_embed, dtype=torch.long))
        self.forward_mode = forward_mode
        self.distance_mode = distance_mode
        self.do_kmeans_init = do_kmeans_init
        self.kmeans_iters = kmeans_iters
        self.kmeans_initted = False
        self.sk_epsilon = sk_epsilon
        self.sk_iters = sk_iters
        self.dead_threshold = dead_threshold
        self.reset_interval = reset_interval
        self._step_count = 0

        self.out_proj = nn.Sequential(
            nn.Linear(embed_dim, embed_dim, bias=False) if sim_vq else nn.Identity(),
            L2Norm(dim=-1) if codebook_normalize else nn.Identity()
        )
        self.quantize_loss = QuantizeLoss(commitment_weight)
        self._init_weights()

    @property
    def weight(self) -> Tensor:
        return self.embedding.weight

    @property
    def device(self) -> torch.device:
        return self.embedding.weight.device

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Embedding):
                nn.init.uniform_(m.weight)
    
    @torch.no_grad()
    def _kmeans_init(self, x: Tensor) -> None:
        kmeans_init_(self.embedding.weight, x=x, max_iters=self.kmeans_iters)
        self.kmeans_initted = True

    @torch.no_grad()
    def _reset_dead_neurons(self, latent: Tensor) -> None:
        total = self.usage_count.sum().float().clamp(min=1.0)
        usage_rate = self.usage_count.float() / total
        dead_mask = usage_rate < self.dead_threshold
        n_dead = dead_mask.sum().item()
        if n_dead == 0:
            return
        n_sample = latent.shape[0]
        if n_sample == 0:
            return
        rand_idx = torch.randint(0, n_sample, (n_dead,), device=latent.device)
        self.embedding.weight.data[dead_mask] = latent[rand_idx].clone()
        self.usage_count[dead_mask] = 0

    def get_item_embeddings(self, item_ids) -> Tensor:
        return self.out_proj(self.embedding(item_ids))

    def forward(self, x, temperature=1.0, use_sk=False) -> QuantizeOutput:
        if self.training and self.do_kmeans_init and not self.kmeans_initted:
            self._kmeans_init(x=x)

        codebook = self.out_proj(self.embedding.weight)
        if self.distance_mode == QuantizeDistance.L2:
            dist = (
                (x ** 2).sum(axis=1, keepdim=True) +
                (codebook.T ** 2).sum(axis=0, keepdim=True) -
                2 * x @ codebook.T
            )
        elif self.distance_mode == QuantizeDistance.COSINE:
            dist = -(
                x / x.norm(dim=1, keepdim=True) @
                (codebook.T / codebook.T.norm(dim=0, keepdim=True))
            )
        else:
            raise ValueError(f"Unsupported Quantize distance mode: {self.distance_mode}")
        
        _, ids = (dist.detach()).min(axis=1)

        mode = self.forward_mode
        if use_sk:
            mode = QuantizeForwardMode.SINKHORN

        if self.training:
            if mode == QuantizeForwardMode.GUMBEL_SOFTMAX:
                weights = gumbel_softmax_sample(-dist, temperature=temperature, device=self.device)
                emb = weights @ codebook
                emb_out = emb
            elif mode == QuantizeForwardMode.STE:
                emb = self.get_item_embeddings(ids)
                emb_out = x + (emb - x).detach()
            elif mode == QuantizeForwardMode.ROTATION_TRICK:
                emb = self.get_item_embeddings(ids)
                emb_out = efficient_rotation_trick_transform(
                    x / (x.norm(dim=-1, keepdim=True) + 1e-8),
                    emb / (emb.norm(dim=-1, keepdim=True) + 1e-8),
                    x
                )
            elif mode == QuantizeForwardMode.SINKHORN:
                B, K = dist.shape
                max_d, min_d = dist.max(), dist.min()
                mid = (max_d + min_d) / 2
                amp = max_d - mid + 1e-5
                dist_norm = (dist - mid) / amp

                row_marginals = torch.full((B, ), 1. / B, device=self.device)
                col_marginals = torch.full((K, ), 1. / K, device=self.device)
                P = _sinkhorn_knopp(
                    cost=dist_norm,
                    row_marginals=row_marginals,
                    col_marginals=col_marginals,
                    eps=self.sk_epsilon,
                    max_iter=self.sk_iters
                ).detach()
                sk_ids = P.argmax(dim=-1)
                emb = self.get_item_embeddings(sk_ids)
                emb_out = x + (emb - x).detach()
                ids = sk_ids
            else:
                raise ValueError(f"Unsupported Quantize forward mode: {mode}")
            loss = self.quantize_loss(query=x, value=emb)
        else:
            emb_out = self.get_item_embeddings(ids)
            loss = self.quantize_loss(query=x, value=emb_out)

        if self.training and self.kmeans_initted:
            ids_flat = ids.view(-1)
            unique, counts = torch.unique(ids_flat, return_counts=True)
            self.usage_count.index_add_(0, unique.long(), counts)
            self._step_count += 1
            if self.reset_interval > 0 and self._step_count % self.reset_interval == 0:
                self._reset_dead_neurons(x.view(-1, self.embed_dim))

        return QuantizeOutput(embeddings=emb_out, ids=ids, loss=loss)

class RQVAE(nn.Module):
    def __init__(
        self,
        in_dim: int = 768,
        num_emb_list: List[int] = None,
        e_dim: int = 64,
        layers: List[int] = None,
        dropout_prob: float = 0.0,
        bn: bool = False,
        loss_type: str = "mse",
        quant_loss_weight: float = 1.0,
        kmeans_init: bool = True,
        kmeans_iters: int = 100,
        dead_threshold: float = 0.01,
        reset_interval: int = 100,
        sk_epsilons: List[float] = None,
        sk_iters: int = 50,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.num_emb_list = num_emb_list or [256, 256, 256, 256]
        self.e_dim = e_dim
        self.hidden_dims = layers or [2048, 1024, 512, 256, 128, 64]
        self.n_layers = len(self.num_emb_list)
        self.quant_loss_weight = quant_loss_weight
        self.sk_epsilons = sk_epsilons or [0.0] * self.n_layers
        self.sk_iters = sk_iters

        self.vq_layers = nn.ModuleList([
            Quantize(
                embed_dim=e_dim,
                n_embed=n_emb,
                do_kmeans_init=kmeans_init,
                kmeans_iters=kmeans_iters,
                dead_threshold=dead_threshold,
                reset_interval=reset_interval,
                commitment_weight=0.25,
                forward_mode=QuantizeForwardMode.STE,
                sk_epsilon=self.sk_epsilons[i],
                sk_iters=sk_iters
            ) for i, n_emb in enumerate(self.num_emb_list)
        ])

        self.encoder = MLP(input_dim=in_dim, hidden_dims=self.hidden_dims, out_dim=e_dim, dropout=dropout_prob)
        self.decoder = MLP(input_dim=e_dim, hidden_dims=self.hidden_dims[::-1], out_dim=in_dim, dropout=dropout_prob)
        self.reconstruction_loss_fn = ReconstructionLoss()

    def forward(self, x: Tensor, use_sk=True):
        res = self.encoder(x)
        quant_loss = 0
        all_indices = []
        quantized_sum = 0
        
        for i, layer in enumerate(self.vq_layers):
            use_sk_layer = use_sk and (self.sk_epsilons[i] > 0)
            quant_out = layer(res, use_sk=use_sk_layer)
            quant_loss += quant_out.loss
            res = res - quant_out.embeddings
            quantized_sum += quant_out.embeddings
            all_indices.append(quant_out.ids)
        
        out = self.decoder(quantized_sum)
        indices = torch.stack(all_indices, dim=-1)
        return out, quant_loss / self.n_layers, indices

    def compute_loss(self, out, quant_loss, xs=None):
        loss_recon = self.reconstruction_loss_fn(out, xs).mean()
        loss_total = loss_recon + self.quant_loss_weight * quant_loss.mean()
        return loss_total, loss_recon

    def get_indices(self, x, use_sk=False):
        with torch.no_grad():
            _, _, indices = self.forward(x, use_sk=use_sk)
        return indices
