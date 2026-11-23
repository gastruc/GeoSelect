import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import nn


class MAEMLPLoss(nn.Module):
    """MAE reconstruction loss: a linear head from encoder tokens to pixel patches.

    Args:
        norm_pix: standardize each target patch before the MSE (MAE's norm_pix_loss).
        target_channels: reconstruct only the first N channels (None = all). S1 uses 2:
            its third channel, vv_dB - vh_dB, is a linear function of the first two.

    Besides the loss, logs the fraction of target variance explained
    (``mae_var_explained``; <= 0 means no better than a constant) and the target
    variance itself.
    """

    def __init__(self, dim, in_channels, patch_size, norm_pix: bool = True, target_channels: int = None):
        super().__init__()
        self.in_channels = int(in_channels)
        self.patch_size = int(patch_size)
        self.target_channels = self.in_channels if target_channels is None else int(target_channels)
        assert 1 <= self.target_channels <= self.in_channels, \
            f"target_channels must be in [1, {self.in_channels}], got {target_channels!r}"
        self.pred = nn.Linear(dim, self.target_channels * self.patch_size ** 2)
        self.norm_pix = bool(norm_pix)

    def forward(self, x, y):
        # y: (B, N, C * P * P), channel-major (module_MAE.patchify_and_apply_mask)
        B, N = y.shape[0], y.shape[1]
        P, C = self.patch_size, self.target_channels
        y = y.view(B, N, self.in_channels, P, P)[:, :, :C]
        if self.norm_pix:
            flat = y.reshape(B, N, -1)
            y = (flat - flat.mean(dim=-1, keepdim=True)) / (flat.var(dim=-1, keepdim=True) + 1.e-6) ** .5
        y = y.reshape(B, N, C, P, P)
        x = self.pred(x).view(B, N, C, P, P)
        loss = (x - y).pow(2).mean()
        with torch.no_grad():
            target_var = (y - y.mean()).pow(2).mean()
            var_explained = (1.0 - loss.detach() / target_var.clamp_min(1e-4)).clamp_min(-1.0)
        return {"mae_loss": loss, "mae_target_var": target_var, "mae_var_explained": var_explained}


def _all_reduce_mean(x: torch.Tensor) -> torch.Tensor:
    """Average `x` across ranks in place-safe fashion (identity if not distributed)."""
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        x = x.clone()
        dist.all_reduce(x, op=dist.ReduceOp.SUM)
        x /= dist.get_world_size()
    return x


class _CenteredTeacher(nn.Module):
    """EMA centre and teacher temperature shared by the DINO and iBOT losses.

    The temperature is warmed up by the LightningModule through ``set_teacher_temp``.
    """

    def __init__(
        self,
        out_dim: int,
        student_temp: float = 0.1,
        warmup_teacher_temp: float = 0.04,
        teacher_temp: float = 0.07,
        center_momentum: float = 0.9,
        center_shape=(1,),
    ):
        super().__init__()
        self.student_temp = student_temp
        self.warmup_teacher_temp = warmup_teacher_temp
        self.final_teacher_temp = teacher_temp
        self.center_momentum = center_momentum
        # Starts at the warmup value; `set_teacher_temp` owns it from then on.
        self.teacher_temp = warmup_teacher_temp
        self.register_buffer("center", torch.zeros(*center_shape, out_dim))

    def set_teacher_temp(self, temp: float) -> None:
        self.teacher_temp = float(temp)

    def teacher_probs(self, logits: torch.Tensor, flat: torch.Tensor) -> torch.Tensor:
        """Centre and sharpen the teacher logits, then update the centre (as in DINO)."""
        probs = F.softmax((logits - self.center) / self.teacher_temp, dim=-1)
        if self.training:
            with torch.no_grad():
                batch_center = _all_reduce_mean(flat.mean(dim=0, keepdim=True))
                self.center.mul_(self.center_momentum).add_(
                    batch_center.view_as(self.center), alpha=1 - self.center_momentum
                )
        return probs


class DINOLoss(_CenteredTeacher):
    """Image-level DINO loss: each teacher global view against every other student view.

    ``local_weight`` weights the local-crop term inside ``dino_loss`` (both terms
    share one centre). Views are stacked view-major: rows [i*B:(i+1)*B] are view i.
    """

    def __init__(
        self,
        out_dim: int,
        student_temp: float = 0.1,
        warmup_teacher_temp: float = 0.04,
        teacher_temp: float = 0.07,
        center_momentum: float = 0.9,
        local_weight: float = 1.0,
    ):
        super().__init__(
            out_dim=out_dim,
            student_temp=student_temp,
            warmup_teacher_temp=warmup_teacher_temp,
            teacher_temp=teacher_temp,
            center_momentum=center_momentum,
            center_shape=(1,),
        )
        self.local_weight = local_weight

    def forward(self, student: dict, teacher: dict) -> dict:
        t_logits = teacher["cls_global"]                 # [nG*B, K]
        s_global = student["cls_global"]                 # [nG*B, K]
        s_local = student["cls_local"]                   # [nL*B, K]
        n_global, n_local = int(teacher["n_global"]), int(student["n_local"])
        B = t_logits.shape[0] // n_global

        t_probs = self.teacher_probs(t_logits, t_logits).detach()
        s_log_global = F.log_softmax(s_global / self.student_temp, dim=-1)

        global_loss = t_logits.new_zeros(())
        n_pairs = 0
        for i in range(n_global):
            t_i = t_probs[i * B : (i + 1) * B]
            for j in range(n_global):
                if i == j:
                    continue
                global_loss = global_loss - (t_i * s_log_global[j * B : (j + 1) * B]).sum(-1).mean()
                n_pairs += 1
        global_loss = global_loss / max(n_pairs, 1)

        local_loss = t_logits.new_zeros(())
        if n_local > 0:
            s_log_local = F.log_softmax(s_local / self.student_temp, dim=-1)
            s_log_local = s_log_local.view(n_local, B, -1)
            for i in range(n_global):
                t_i = t_probs[i * B : (i + 1) * B]
                local_loss = local_loss - (t_i[None] * s_log_local).sum(-1).mean()
            local_loss = local_loss / n_global

        with torch.no_grad():
            # both collapse to 0 when every image lands on the same prototype
            teacher_entropy = -(t_probs * torch.log(t_probs.clamp(min=1e-8))).sum(-1).mean()
            prototype_usage = t_probs.mean(0)
            prototype_entropy = -(
                prototype_usage * torch.log(prototype_usage.clamp(min=1e-8))
            ).sum()

        return {
            "dino_loss": global_loss + self.local_weight * local_loss,
            "dino_global": global_loss.detach(),
            "dino_local": local_loss.detach(),
            "dino_teacher_temp": torch.as_tensor(self.teacher_temp, device=t_logits.device),
            "dino_teacher_entropy": teacher_entropy,
            "dino_prototype_entropy": prototype_entropy,
        }


class IBOTPatchLoss(_CenteredTeacher):
    """iBOT loss: each masked student patch predicts the teacher's assignment of that patch.

    Both branches arrive gathered to a fixed budget of masked positions
    (``DINOv2Network._select_masked``); ``patch_weight`` is 0 on unused slots and
    1 / n_masked of the crop otherwise, so every crop weighs the same.
    """

    def __init__(
        self,
        out_dim: int,
        student_temp: float = 0.1,
        warmup_teacher_temp: float = 0.04,
        teacher_temp: float = 0.07,
        center_momentum: float = 0.9,
    ):
        super().__init__(
            out_dim=out_dim,
            student_temp=student_temp,
            warmup_teacher_temp=warmup_teacher_temp,
            teacher_temp=teacher_temp,
            center_momentum=center_momentum,
            center_shape=(1,),
        )

    def forward(self, student: dict, teacher: dict) -> dict:
        t_logits = teacher["patch"]                       # [budget, K]
        s_logits = student["patch"]                       # [budget, K]
        weight = teacher["patch_weight"].to(s_logits.dtype)   # [budget]
        denom = teacher["patch_denom"].to(s_logits.dtype)     # scalar

        t_probs = self.teacher_probs(t_logits, t_logits).detach()
        s_log = F.log_softmax(s_logits / self.student_temp, dim=-1)

        per_token = -(t_probs * s_log).sum(-1)            # [budget]
        loss = (per_token * weight).sum() / denom

        with torch.no_grad():
            mask = teacher["mask"]
            mask_rate = mask.to(s_log.dtype).mean()
            # below 1, ibot_token_budget is too small for the masking rate
            n_masked_total = mask.sum().clamp(min=1)
            covered = (weight > 0).sum().to(s_log.dtype) / n_masked_total

        return {
            "ibot_loss": loss,
            "ibot_mask_rate": mask_rate,
            "ibot_budget_coverage": covered,
        }


class KoLeoLoss(nn.Module):
    """KoLeo regulariser (DINOv2): pushes each feature away from its nearest batch neighbour, per view and rank."""

    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def _koleo(self, x: torch.Tensor) -> torch.Tensor:
        x = F.normalize(x, p=2, dim=-1, eps=self.eps)
        dots = x @ x.t()
        # a point is never its own nearest neighbour
        dots = dots - 2.0 * torch.eye(dots.shape[0], device=dots.device, dtype=dots.dtype)
        nn_index = dots.argmax(dim=1)
        distances = (x - x[nn_index]).norm(p=2, dim=-1)
        return -torch.log(distances + self.eps).mean()

    def forward(self, student: dict, teacher: dict) -> dict:
        feats = student["cls_feat"]                        # [nG*B, D]
        n_global = int(student["n_global"])
        B = feats.shape[0] // n_global
        loss = feats.new_zeros(())
        for i in range(n_global):
            loss = loss + self._koleo(feats[i * B : (i + 1) * B].float())
        return {"koleo_loss": loss / n_global}


def _all_reduce_mean_with_grad(x: torch.Tensor) -> torch.Tensor:
    """Differentiable cross-rank mean (identity if not distributed).

    Every rank then computes the same loss, and the backward all-reduce makes each
    local gradient world_size x that of the global statistic, which DDP's gradient
    averaging divides back out.
    """
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        import torch.distributed.nn as dist_nn

        return dist_nn.all_reduce(x, op=dist.ReduceOp.SUM) / dist.get_world_size()
    return x


class LeJEPAInvariance(nn.Module):
    """LeJEPA prediction term: every view's projection is pulled onto the mean
    projection of the global views of the same image, without stop-gradient
    (SIGReg, not an asymmetry, prevents collapse)."""

    def forward(self, pred: dict, _=None) -> dict:
        n_global, n_local = int(pred["n_global"]), int(pred["n_local"])
        proj = pred["proj"].float()
        proj = proj.view(n_global + n_local, -1, proj.shape[-1])     # [V, B, K]
        centers = proj[:n_global].mean(dim=0, keepdim=True)
        per_view = (centers - proj).square().mean(dim=(1, 2))         # [V]
        return {
            "inv_loss": per_view.mean(),
            "inv_global": per_view[:n_global].mean().detach(),
            "inv_local": (per_view[n_global:].mean() if n_local > 0 else per_view.new_zeros(())).detach(),
        }


class LeJEPASIGReg(nn.Module):
    """SIGReg (Sketched Isotropic Gaussian Regularisation) of LeJEPA.

    Projects the embeddings onto ``num_slices`` random unit directions and, on each,
    measures the Epps-Pulley distance between the empirical characteristic function
    of the batch and that of N(0, 1):

        EP = N * integral |phi_emp(t) - exp(-t^2/2)|^2 exp(-t^2/2) dt

    per view, averaged over views and slices. The integral runs over [0, t_max] and
    is doubled (the integrand is even). The characteristic function is averaged
    across ranks, so the slices come from a generator seeded by a step counter:
    every rank draws the same directions and a resumed run continues the sequence.
    Computed in fp32 whatever the autocast context.
    """

    def __init__(self, num_slices: int = 256, knots: int = 17, t_max: float = 3.0):
        super().__init__()
        self.num_slices = num_slices
        t = torch.linspace(0, t_max, knots, dtype=torch.float32)
        dt = t_max / (knots - 1)
        # trapezoid weights on [0, t_max], doubled for the mirrored half
        weights = torch.full((knots,), 2 * dt, dtype=torch.float32)
        weights[[0, -1]] = dt
        phi = torch.exp(-t.square() / 2.0)
        self.register_buffer("t", t, persistent=False)
        self.register_buffer("phi", phi, persistent=False)
        self.register_buffer("weights", weights * phi, persistent=False)
        self.register_buffer("step", torch.zeros((), dtype=torch.long))

    def forward(self, pred: dict, _=None) -> dict:
        n_views = int(pred["n_global"]) + int(pred["n_local"])
        with torch.autocast(device_type=pred["proj"].device.type, enabled=False):
            proj = pred["proj"].float()
            B = proj.shape[0] // n_views
            proj = proj.view(n_views, B, -1)                              # [V, B, K]

            gen = torch.Generator(device=proj.device)
            gen.manual_seed(int(self.step.item()))
            A = torch.randn(proj.shape[-1], self.num_slices, generator=gen, device=proj.device)
            A = A / A.norm(p=2, dim=0, keepdim=True)

            x_t = (proj @ A).unsqueeze(-1) * self.t                       # [V, B, S, T]
            ecf = torch.stack([x_t.cos().mean(dim=1), x_t.sin().mean(dim=1)])  # [2, V, S, T]
            ecf = _all_reduce_mean_with_grad(ecf)
            err = (ecf[0] - self.phi).square() + ecf[1].square()          # [V, S, T]
            world_size = dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1
            statistic = (err @ self.weights) * (B * world_size)            # [V, S]

            with torch.no_grad():
                # collapse diagnostics: a healthy embedding has per-dimension std ~1, mean ~0
                flat = proj.reshape(-1, proj.shape[-1])
                proj_std = flat.std(dim=0).mean()
                proj_mean = flat.mean(dim=0).abs().mean()

        if self.training:
            self.step += 1
        return {"sigreg_loss": statistic.mean(), "sigreg_proj_std": proj_std, "sigreg_proj_absmean": proj_mean}


AVERAGE = {False: lambda x: x, True: lambda x: x.mean()}


class Losses(nn.Module):
    """Weighted sum of the ``*_loss`` outputs of several losses; other outputs are logged as is."""

    def __init__(self, losses, weight):
        super().__init__()
        assert len(losses)
        assert losses.keys() == weight.keys()
        self.loss = nn.ModuleDict(losses)
        self.weight = weight

    def forward(self, x, y, average=True):
        output = {"loss": 0}
        for loss_name, loss in self.loss.items():
            weight = self.weight[loss_name]
            if weight == 0:
                continue
            for k, v in loss(x, y).items():
                if k.endswith("_loss"):
                    v = AVERAGE[average](v)
                    output["loss"] += weight * v
                output[k] = v
        return output
