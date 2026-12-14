"""
Atom-match distillation for DreaMS pre-training (DreaMS x MolHighlighter).

L_total = L_SSL + lambda(t) * L_atom

- L_SSL: the unchanged DreaMS masked-peak + retention-order loss, computed by the contained DreaMS model.
- L_atom: BCE between student per-atom probabilities and the MolHighlighter teacher's soft per-atom
  probabilities, averaged over real (non-padding) atoms, weighted per pair by w_pair.
- lambda(t) = lambda_max * min(1, global_step / T_warm), so it continues correctly after --resume.

The DreaMS class is not modified: DreaMSAtomMatch contains a DreaMS instance (self.dreams). The encoder can be
extracted as the `dreams.*` keys of a checkpoint (see `extract_dreams_state_dict`).
"""
import math
import torch
from torch import nn
import torch.nn.functional as F
import pytorch_lightning as pl
from dreams.models.dreams.dreams import DreaMS
from dreams.models.optimization.schedulers import NoamScheduler


class AtomMatchHead(nn.Module):
    """
    Low-capacity bilinear head: s_ip = a_i^T W z_p for atom embeddings a_i (frozen FLARE GCN, precomputed) and
    DreaMS peak embeddings z_p (incl. the precursor token), pooled over peaks per atom, plus a scalar bias.
    Returns logits (the sigmoid is applied inside the loss, `binary_cross_entropy_with_logits`, for stability).

    Pooling:
    - 'lse': plain logsumexp over real peaks (a soft maximum: one strongly matching peak is enough).
    - 'softmax': softmax(s_i.)-weighted average of s_i. over real peaks.
    """

    def __init__(self, d_atom: int = 512, d_peak: int = 1024, pool: str = 'lse'):
        super().__init__()
        assert pool in {'lse', 'softmax'}
        self.pool = pool
        self.W = nn.Linear(d_peak, d_atom, bias=False)  # W z_p
        self.bias = nn.Parameter(torch.zeros(()))

    def forward(self, atom_embs, peak_embs, peak_mask):
        """
        :param atom_embs: [B, A, d_atom] (padded atoms may hold anything; mask them in the loss)
        :param peak_embs: [B, P, d_peak]
        :param peak_mask: [B, P] bool, True for real peaks (incl. precursor token)
        :return: logits [B, A]
        """
        s = torch.einsum('bad,bpd->bap', atom_embs, self.W(peak_embs))  # [B, A, P]
        pad = ~peak_mask[:, None, :]
        if self.pool == 'lse':
            logits = torch.logsumexp(s.masked_fill(pad, float('-inf')), dim=-1)
        else:
            w = torch.softmax(s.masked_fill(pad, float('-inf')), dim=-1)
            logits = (w * s.masked_fill(pad, 0.)).sum(dim=-1)
        return logits + self.bias


class DreaMSAtomMatch(pl.LightningModule):
    """
    Multi-task pre-training wrapper: contains an unmodified DreaMS ("has-a") plus an AtomMatchHead.

    Training batches are either a plain SSL batch (lambda_max == 0, no atom stream) or a dict {'ssl': ..., 'atom': ...}
    from a CombinedLoader. Validation dataloader 0 is the SSL validation set, dataloader 1 (if present) the atom
    validation pairs.

    Logging: the contained DreaMS calls `self.log(...)`, which only works on the top-level LightningModule. Its
    log/log_dict are redirected to this module. Key names stay as in the baseline except 'Train loss' (the SSL loss)
    -> 'Train SSL loss', so that 'Train loss' is the total loss monitored by ModelCheckpoint. 'Val loss' stays the
    SSL validation loss (comparable to the baseline); the atom validation loss is 'Val atom loss'.
    """

    def __init__(self, args, spec_preproc):
        super().__init__()
        self.save_hyperparameters()

        self.dreams = DreaMS(args, spec_preproc)
        # Redirect the contained model's logging (instance attributes shadow the LightningModule methods)
        self.dreams.log = self._log_from_dreams
        self.dreams.log_dict = self._log_dict_from_dreams

        self.lam_max = args.atom_loss_w
        self.T_warm = args.atom_loss_w_warmup_steps
        self.lr = args.lr
        self.weight_decay = args.weight_decay
        self.n_warmup_steps = args.n_warmup_steps

        # With lambda_max == 0 no head is built, so the parameters and RNG use match the baseline
        # (and DDP with find_unused_parameters=False does not complain about unused head parameters).
        self.head = AtomMatchHead(d_atom=args.atom_emb_dim, d_peak=self.dreams.d_model, pool=args.atom_pool) \
            if self.lam_max > 0 else None

    # ---------------------------------------------------------------- logging redirection
    _RENAME = {'Train loss': 'Train SSL loss'}

    def _log_from_dreams(self, name, value, *args, **kwargs):
        kwargs['add_dataloader_idx'] = False
        self.log(self._RENAME.get(name, name), value, *args, **kwargs)

    def _log_dict_from_dreams(self, dictionary, *args, **kwargs):
        kwargs['add_dataloader_idx'] = False
        self.log_dict({self._RENAME.get(k, k): v for k, v in dictionary.items()}, *args, **kwargs)

    # ---------------------------------------------------------------- weights
    def load_dreams_weights(self, ckpt_pth):
        """
        Initialize the contained DreaMS from a plain DreaMS checkpoint (e.g. the baseline). Only weights: the
        optimizer, scheduler and step counter start fresh, and the head stays newly initialized.
        """
        state = torch.load(ckpt_pth, map_location='cpu')['state_dict']
        self.dreams.load_state_dict(state, strict=True)

    # ---------------------------------------------------------------- losses
    def lam(self):
        if self.lam_max == 0:
            return 0.0
        if self.T_warm == 0:
            return self.lam_max
        return self.lam_max * min(1.0, self.global_step / self.T_warm)

    def atom_loss(self, batch):
        spec = batch['spec']
        peak_embs = self.dreams(spec)  # unmasked, unaugmented query pass: [B, 1 + n_peaks, d_model]
        peak_mask = spec[:, :, 0] != 0  # same padding convention as DreaMS.forward
        # Cast stored atom embeddings (float32 or float16 on disk) to the model dtype
        logits = self.head(batch['atom_embs'].to(peak_embs.dtype), peak_embs, peak_mask)  # [B, A]

        teacher = batch['teacher_probs'].to(logits.dtype)
        bce = F.binary_cross_entropy_with_logits(logits, teacher, reduction='none')
        weights = batch['atom_mask'].to(bce.dtype) * batch['w_pair'][:, None]  # per-atom weights
        return (bce * weights).sum() / weights.sum()

    # ---------------------------------------------------------------- Lightning hooks
    def training_step(self, batch, batch_idx):
        if 'ssl' in batch:
            ssl_batch, atom_batch = batch['ssl'], batch.get('atom')
        else:
            ssl_batch, atom_batch = batch, None

        loss_ssl, _ = self.dreams.step(ssl_batch, batch_idx, 'Train')
        lam = self.lam()

        if self.head is not None and atom_batch is not None:
            loss_atom = self.atom_loss(atom_batch)
            loss = loss_ssl + lam * loss_atom
            self.log('Train atom loss', loss_atom, sync_dist=True)
        else:
            loss = loss_ssl

        self.log('atom lambda', lam, sync_dist=True)
        self.log('Train loss', loss, sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        if dataloader_idx == 0:
            return self.dreams.step(batch, batch_idx, 'Val')[0]
        loss_atom = self.atom_loss(batch)
        self.log('Val atom loss', loss_atom, sync_dist=True, add_dataloader_idx=False)
        return loss_atom

    def on_validation_epoch_end(self):
        # Keep the baseline's end-of-validation checks (they are skipped when the NIST20/MoNA files are absent)
        self.dreams.on_validation_epoch_end()

    def configure_optimizers(self):
        # Same optimizer and Noam schedule as DreaMS.configure_optimizers, over encoder + head
        optimizer = torch.optim.Adam(self.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        if self.n_warmup_steps and self.n_warmup_steps > 0:
            lr_scheduler = {
                'scheduler': NoamScheduler(optimizer, self.n_warmup_steps),
                'interval': 'step',
                'frequency': 1,
            }
            return [optimizer], [lr_scheduler]
        return optimizer


def extract_dreams_state_dict(ckpt_pth):
    """ State dict of the contained DreaMS encoder (the `dreams.` prefix stripped), loadable into a plain DreaMS. """
    state = torch.load(ckpt_pth, map_location='cpu')['state_dict']
    return {k[len('dreams.'):]: v for k, v in state.items() if k.startswith('dreams.')}
