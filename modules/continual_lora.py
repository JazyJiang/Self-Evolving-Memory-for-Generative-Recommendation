import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ContinualLoRALinear(nn.Module):
    """
    Continual LoRA adapter wrapping a single nn.Linear layer in T5.
    At each block, one active (A, B) adapter is trained. Previous adapters
    are stored in A_matrices/B_matrices and used for KL/L2/ortho penalties.
    """
    def __init__(self, orig_linear: nn.Linear, r: int, alpha: float,
                 dropout: float = 0.0, num_blocks: int = 5,
                 option: str = "kldiv"):
        super().__init__()
        self.orig = orig_linear
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r
        self.dropout = nn.Dropout(dropout)
        self.num_blocks = num_blocks
        self.current_block = 0
        self.merged = False
        self.option = option

        in_f, out_f = orig_linear.in_features, orig_linear.out_features
        device, dtype = orig_linear.weight.device, orig_linear.weight.dtype

        self.A = nn.Parameter(torch.zeros(r, in_f, device=device, dtype=dtype))
        self.B = nn.Parameter(torch.zeros(out_f, r, device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        nn.init.zeros_(self.B)

        self.A_matrices = nn.ParameterList([])
        self.B_matrices = nn.ParameterList([])

        self.kl_weight = 1.0
        self.l2_weight = 1.0
        self.ortho_weight = 1.0

    # ── Proxy attributes needed by T5 internals (e.g. isinstance(wo.weight, Tensor)) ──
    @property
    def weight(self):
        return self.orig.weight

    @property
    def bias(self):
        return self.orig.bias

    @property
    def in_features(self):
        return self.orig.in_features

    @property
    def out_features(self):
        return self.orig.out_features

    def set_current_block(self, block_id: int):
        assert 0 <= block_id < self.num_blocks
        self.current_block = block_id
        if 'noinherit' in self.option:
            nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
            nn.init.zeros_(self.B)
        self._update_parameter_gradients()

    def _update_parameter_gradients(self):
        self.A.requires_grad = True
        self.B.requires_grad = True
        for i in range(len(self.A_matrices)):
            self.A_matrices[i].requires_grad = False
            self.B_matrices[i].requires_grad = False

    def save_current_matrices(self):
        self.A_matrices.append(nn.Parameter(self.A.data.clone()))
        self.B_matrices.append(nn.Parameter(self.B.data.clone()))

    def compute_l2_loss(self):
        if len(self.A_matrices) == 0:
            return torch.tensor(0.0, device=self.A.device, dtype=self.A.dtype)
        reg_loss = 0.0
        for i in range(len(self.A_matrices)):
            if 'latest' in self.option and i != len(self.A_matrices) - 1:
                continue
            A_prev = self.A_matrices[i].detach()
            B_prev = self.B_matrices[i].detach()
            reg_loss += torch.norm(self.A - A_prev, p=2) + torch.norm(self.B - B_prev, p=2)
        if 'latest' in self.option:
            return reg_loss
        return reg_loss / len(self.A_matrices)

    def compute_orthogonal_loss(self):
        if len(self.A_matrices) == 0:
            return torch.tensor(0.0, device=self.A.device, dtype=self.A.dtype)
        ortho_loss = 0.0
        for i in range(len(self.A_matrices)):
            if 'latest' in self.option and i != len(self.A_matrices) - 1:
                continue
            A_prev = self.A_matrices[i].detach()
            B_prev = self.B_matrices[i].detach()
            A_ortho = torch.matmul(self.A, A_prev.t())
            ortho_loss += torch.sum(torch.square(A_ortho))
            B_ortho = torch.matmul(self.B.t(), B_prev)
            ortho_loss += torch.sum(torch.square(B_ortho))
        if 'latest' in self.option:
            return ortho_loss
        return ortho_loss / len(self.A_matrices)

    def compute_kl_divergence_loss(self):
        if len(self.A_matrices) == 0:
            return torch.tensor(0.0, device=self.A.device, dtype=self.A.dtype)
        kl_loss = 0.0
        eps = 1e-8
        for i in range(len(self.A_matrices)):
            if 'latest' in self.option and i != len(self.A_matrices) - 1:
                continue
            A_prev = self.A_matrices[i].detach()
            B_prev = self.B_matrices[i].detach()
            A_curr_flat = F.softmax(self.A.flatten(), dim=0)
            A_prev_flat = F.softmax(A_prev.flatten(), dim=0)
            B_curr_flat = F.softmax(self.B.flatten(), dim=0)
            B_prev_flat = F.softmax(B_prev.flatten(), dim=0)
            A_curr_flat = (A_curr_flat + eps) / (A_curr_flat + eps).sum()
            A_prev_flat = (A_prev_flat + eps) / (A_prev_flat + eps).sum()
            B_curr_flat = (B_curr_flat + eps) / (B_curr_flat + eps).sum()
            B_prev_flat = (B_prev_flat + eps) / (B_prev_flat + eps).sum()
            A_kl = torch.clamp(
                torch.sum(A_curr_flat * torch.log(A_curr_flat / A_prev_flat)), min=0.0)
            B_kl = torch.clamp(
                torch.sum(B_curr_flat * torch.log(B_curr_flat / B_prev_flat)), min=0.0)
            kl_loss += A_kl + B_kl
        if 'latest' in self.option:
            return kl_loss
        return kl_loss / len(self.A_matrices)

    def compute_continual_loss(self):
        total = torch.tensor(0.0, device=self.A.device, dtype=self.A.dtype)
        l2_val = 0.0
        ortho_val = 0.0
        kl_val = 0.0
        if 'l2' in self.option:
            l2_val = self.compute_l2_loss()
            total = total + self.l2_weight * l2_val
        if 'orthogonal' in self.option:
            ortho_val = self.compute_orthogonal_loss()
            total = total + self.ortho_weight * ortho_val
        if 'kldiv' in self.option:
            kl_val = self.compute_kl_divergence_loss()
            total = total + self.kl_weight * kl_val
        return total, {
            'l2_loss': l2_val.item() if torch.is_tensor(l2_val) else l2_val,
            'ortho_loss': ortho_val.item() if torch.is_tensor(ortho_val) else ortho_val,
            'kl_loss': kl_val.item() if torch.is_tensor(kl_val) else kl_val,
            'total_cl_loss': total.item(),
        }

    def forward(self, x):
        if self.merged:
            return self.orig(x)
        base = self.orig(x)
        dropped = self.dropout(x)
        if 'cumulative' in self.option and self.current_block > 0:
            for i in range(self.current_block):
                if 'latest' in self.option and i != self.current_block - 1:
                    continue
                A_norm = self.A_matrices[i] / (torch.norm(self.A_matrices[i]) + 1e-8)
                B_norm = self.B_matrices[i] / (torch.norm(self.B_matrices[i]) + 1e-8)
                base = base + self.scaling * (dropped @ A_norm.t()) @ B_norm.t()
        return base + self.scaling * (dropped @ self.A.t()) @ self.B.t()

    def merge(self):
        if not self.merged:
            self.orig.weight.data += (self.B @ self.A) * self.scaling
            self.merged = True

    def unmerge(self):
        if self.merged:
            self.orig.weight.data -= (self.B @ self.A) * self.scaling
            self.merged = False


# LoRA target modules for T5
# Encoder: block.N.layer.0.SelfAttention.{q,k,v,o}, block.N.layer.1.DenseReluDense.wo
# Decoder: block.N.layer.0.SelfAttention.{q,k,v,o},
#          block.N.layer.1.EncDecAttention.{q,k,v,o},
#          block.N.layer.2.DenseReluDense.wo

LORA_TARGET_SUFFIXES = [".q", ".k", ".v", ".o", ".wo"]


def _is_target_module(full_name: str) -> bool:
    return any(full_name.endswith(s) for s in LORA_TARGET_SUFFIXES)


def apply_continual_lora(model, r: int, alpha: float, dropout: float,
                         num_blocks: int = 5, option: str = "kldiv",
                         freeze_base: bool = False):
    """
    Inject ContinualLoRALinear into T5 encoder/decoder attention (q/k/v/o)
    and DenseReluDense output (wo) layers.
    freeze_base=True: standard LoRA. freeze_base=False (default): full FT + LoRA.
    """
    if freeze_base:
        for p in model.parameters():
            p.requires_grad = False

    def _inject(mod, prefix=""):
        for nm, child in list(mod.named_children()):
            full = f"{prefix}.{nm}" if prefix else nm
            if isinstance(child, nn.Linear) and _is_target_module(full):
                setattr(mod, nm, ContinualLoRALinear(
                    child, r=r, alpha=alpha, dropout=dropout,
                    num_blocks=num_blocks, option=option))
            else:
                _inject(child, full)
    _inject(model)


def set_current_block(model, block_id: int):
    for _, module in model.named_modules():
        if isinstance(module, ContinualLoRALinear):
            module.set_current_block(block_id)


def save_current_matrices(model):
    for _, module in model.named_modules():
        if isinstance(module, ContinualLoRALinear):
            module.save_current_matrices()


def print_trainable_parameters(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable params: {trainable:,d} || all params: {total:,d} || "
          f"trainable%: {100 * trainable / total:.2f}%")


def merge_and_unwrap(model):
    """
    Merge all ContinualLoRALinear adapters into their base nn.Linear weights
    and replace each wrapper with the bare merged Linear, returning a standard
    T5 model that can be saved/loaded by vanilla HuggingFace test.py paths.
    """
    def _unwrap(mod, prefix=""):
        for nm, child in list(mod.named_children()):
            if isinstance(child, ContinualLoRALinear):
                child.merge()
                setattr(mod, nm, child.orig)
            else:
                _unwrap(child, f"{prefix}.{nm}" if prefix else nm)
    _unwrap(model)
    return model


class DualContinualLoRALinear(nn.Module):
    """
    Dual-branch continual LoRA for LSAT: long adapter (inherited, KL-regularized)
    and short adapter (from-scratch each stage, no regularization).
    Forward selects branch via active_branch attribute.
    """
    def __init__(self, orig_linear: nn.Linear, r: int, alpha: float,
                 dropout: float = 0.0, num_blocks: int = 5, option: str = "kldiv"):
        super().__init__()
        self.orig = orig_linear
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r
        self.dropout = nn.Dropout(dropout)
        self.num_blocks = num_blocks
        self.current_block = 0
        self.merged = False
        self.option = option
        self.active_branch = "long"

        in_f, out_f = orig_linear.in_features, orig_linear.out_features
        device, dtype = orig_linear.weight.device, orig_linear.weight.dtype

        # ── Long adapter (inherited from previous stage) ──
        self.A_long = nn.Parameter(torch.zeros(r, in_f, device=device, dtype=dtype))
        self.B_long = nn.Parameter(torch.zeros(out_f, r, device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.A_long, a=math.sqrt(5))
        nn.init.zeros_(self.B_long)
        self.long_A_matrices = nn.ParameterList([])
        self.long_B_matrices = nn.ParameterList([])

        # ── Short adapter (from-scratch each stage) ──
        self.A_short = nn.Parameter(torch.zeros(r, in_f, device=device, dtype=dtype))
        self.B_short = nn.Parameter(torch.zeros(out_f, r, device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.A_short, a=math.sqrt(5))
        nn.init.zeros_(self.B_short)
        self.short_A_matrices = nn.ParameterList([])
        self.short_B_matrices = nn.ParameterList([])

        self.kl_weight = 1.0

    # ── Proxy for T5 internals ──
    @property
    def weight(self):
        return self.orig.weight
    @property
    def bias(self):
        return self.orig.bias
    @property
    def in_features(self):
        return self.orig.in_features
    @property
    def out_features(self):
        return self.orig.out_features

    # ── Branch switching ──
    def _active_A(self):
        return self.A_long if self.active_branch == "long" else self.A_short
    def _active_B(self):
        return self.B_long if self.active_branch == "long" else self.B_short

    def set_current_block(self, block_id: int, branch: str = "long"):
        assert 0 <= block_id < self.num_blocks
        self.current_block = block_id
        self.active_branch = branch
        if branch == "short":
            nn.init.kaiming_uniform_(self.A_short, a=math.sqrt(5))
            nn.init.zeros_(self.B_short)
        elif 'noinherit' in self.option:
            nn.init.kaiming_uniform_(self.A_long, a=math.sqrt(5))
            nn.init.zeros_(self.B_long)
        self._update_parameter_gradients()

    def _update_parameter_gradients(self):
        for p in [self.A_long, self.B_long, self.A_short, self.B_short]:
            p.requires_grad = False
        self._active_A().requires_grad = True
        self._active_B().requires_grad = True
        for i in range(len(self.long_A_matrices)):
            self.long_A_matrices[i].requires_grad = False
            self.long_B_matrices[i].requires_grad = False
        for i in range(len(self.short_A_matrices)):
            self.short_A_matrices[i].requires_grad = False
            self.short_B_matrices[i].requires_grad = False

    def save_current_matrices(self):
        if self.active_branch == "long":
            self.long_A_matrices.append(nn.Parameter(self.A_long.data.clone()))
            self.long_B_matrices.append(nn.Parameter(self.B_long.data.clone()))
        else:
            self.short_A_matrices.append(nn.Parameter(self.A_short.data.clone()))
            self.short_B_matrices.append(nn.Parameter(self.B_short.data.clone()))

    def compute_kl_divergence_loss(self):
        """KL regularization only for LONG branch against previous long states."""
        if len(self.long_A_matrices) == 0:
            return torch.tensor(0.0, device=self.A_long.device, dtype=self.A_long.dtype)
        kl_loss = 0.0
        eps = 1e-8
        for i in range(len(self.long_A_matrices)):
            if 'latest' in self.option and i != len(self.long_A_matrices) - 1:
                continue
            A_prev = self.long_A_matrices[i].detach()
            B_prev = self.long_B_matrices[i].detach()
            A_curr = (F.softmax(self.A_long.flatten(), dim=0) + eps)
            A_prev_f = (F.softmax(A_prev.flatten(), dim=0) + eps)
            B_curr = (F.softmax(self.B_long.flatten(), dim=0) + eps)
            B_prev_f = (F.softmax(B_prev.flatten(), dim=0) + eps)
            A_curr = A_curr / A_curr.sum()
            A_prev_f = A_prev_f / A_prev_f.sum()
            B_curr = B_curr / B_curr.sum()
            B_prev_f = B_prev_f / B_prev_f.sum()
            A_kl = torch.clamp(torch.sum(A_curr * torch.log(A_curr / A_prev_f)), min=0.0)
            B_kl = torch.clamp(torch.sum(B_curr * torch.log(B_curr / B_prev_f)), min=0.0)
            kl_loss += A_kl + B_kl
        if 'latest' in self.option:
            return kl_loss
        return kl_loss / len(self.long_A_matrices)

    def compute_continual_loss(self):
        if 'kldiv' in self.option:
            kl = self.compute_kl_divergence_loss()
            return self.kl_weight * kl, {'kl_loss': kl.item()}
        return torch.tensor(0.0, device=self.A_long.device), {}

    def forward(self, x):
        if self.merged:
            return self.orig(x)
        base = self.orig(x)
        dropped = self.dropout(x)
        A = self._active_A()
        B = self._active_B()
        return base + self.scaling * (dropped @ A.t()) @ B.t()

    def merge_long(self):
        self.orig.weight.data += (self.B_long @ self.A_long) * self.scaling

    def merge_short(self):
        self.orig.weight.data += (self.B_short @ self.A_short) * self.scaling


def apply_dual_lora(model, r: int, alpha: float, dropout: float,
                    num_blocks: int = 5, option: str = "kldiv",
                    freeze_base: bool = False):
    """Inject DualContinualLoRALinear into T5 encoder+decoder.
    freeze_base=True: standard LoRA (only A/B trainable).
    freeze_base=False (default for full-FT+LoRA): all params trainable."""
    if freeze_base:
        for p in model.parameters():
            p.requires_grad = False

    def _inject(mod, prefix=""):
        for nm, child in list(mod.named_children()):
            full = f"{prefix}.{nm}" if prefix else nm
            if isinstance(child, nn.Linear) and _is_target_module(full):
                setattr(mod, nm, DualContinualLoRALinear(
                    child, r=r, alpha=alpha, dropout=dropout,
                    num_blocks=num_blocks, option=option))
            else:
                _inject(child, full)
    _inject(model)


def set_dual_current_block(model, block_id: int, branch: str):
    for _, mod in model.named_modules():
        if isinstance(mod, DualContinualLoRALinear):
            mod.set_current_block(block_id, branch)


def save_dual_current_matrices(model):
    for _, mod in model.named_modules():
        if isinstance(mod, DualContinualLoRALinear):
            mod.save_current_matrices()


def print_dual_trainable_parameters(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"trainable params: {trainable:,d} / {total:,d} ({100*trainable/total:.2f}%)")


def merge_dual_and_unwrap(model, branch: str = "long"):
    """Merge specified branch LoRA into base, unwrap to plain T5."""
    def _unwrap(mod):
        for nm, child in list(mod.named_children()):
            if isinstance(child, DualContinualLoRALinear):
                if branch == "long":
                    child.merge_long()
                else:
                    child.merge_short()
                setattr(mod, nm, child.orig)
            else:
                _unwrap(child)
    _unwrap(model)
    return model
