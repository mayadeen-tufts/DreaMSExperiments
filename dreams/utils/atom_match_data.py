"""
Atom-pair data for DreaMS atom-match distillation (see dreams/models/dreams/atom_match.py).

Input: an atom-pair HDF5 written by experiments/molhighlighter_preprocessing/pack_atom_dataset.py
  /pairs/query_gems_row  int64 [N]    row of the query spectrum in the GeMS HDF5 (path in attrs['gems_hdf5'])
  /pairs/ref_mol_id      int32 [N]    index into /molecules
  /pairs/teacher_offsets int64 [N+1]  ragged index into /pairs/teacher_probs
  /pairs/teacher_probs   float32      teacher per-atom probabilities (RDKit MolFromSmiles atom order)
  /pairs/w_pair          float32 [N]  per-pair weight
  /molecules/atom_offsets int64 [M+1] ragged index into /molecules/atom_embs
  /molecules/atom_embs   [n_atoms, d_atom] frozen FLARE GCN atom embeddings (same atom order)

Query spectra are read from the GeMS HDF5 (not duplicated) and preprocessed like the SSL stream, but without
masking and without m/z-shift augmentation.
"""
from pathlib import Path
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset
import pytorch_lightning as pl
from dreams.definitions import SPECTRUM, PRECURSOR_MZ


class AtomPairDataset(Dataset):

    def __init__(self, in_pth: Path, spec_preproc, gems_pth: Path = None, logger=None):
        self.spec_preproc = spec_preproc

        with h5py.File(in_pth, 'r') as f:
            self.query_gems_row = f['pairs/query_gems_row'][:]
            self.ref_mol_id = f['pairs/ref_mol_id'][:].astype(np.int64)
            self.teacher_offsets = f['pairs/teacher_offsets'][:]
            self.teacher_probs = f['pairs/teacher_probs'][:]
            self.w_pair = f['pairs/w_pair'][:].astype(np.float32)
            self.atom_offsets = f['molecules/atom_offsets'][:]
            if logger:
                logger.info(f'Loading atom embeddings {f["molecules/atom_embs"].shape} from {in_pth}...')
            self.atom_embs = f['molecules/atom_embs'][:]
            if gems_pth is None:
                gems_pth = Path(f.attrs['gems_hdf5'])

        # Teacher probabilities and atom embeddings must describe the same atoms
        n_teacher = np.diff(self.teacher_offsets)
        n_atoms = np.diff(self.atom_offsets)[self.ref_mol_id]
        assert (n_teacher == n_atoms).all(), 'Teacher atom counts do not match reference molecule atom counts.'

        # Load only the query spectra that are used, in sorted row order
        self.gems_pth = Path(gems_pth)
        rows = np.unique(self.query_gems_row)
        if logger:
            logger.info(f'Loading {len(rows)} query spectra from {self.gems_pth}...')
        with h5py.File(self.gems_pth, 'r') as f:
            if len(rows) > 0.5 * f[SPECTRUM].shape[0]:
                self.spectra = f[SPECTRUM][:][rows]
                self.prec_mzs = f[PRECURSOR_MZ][:][rows]
            else:
                self.spectra = f[SPECTRUM][rows]
                self.prec_mzs = f[PRECURSOR_MZ][rows]
        self.spec_idx = np.searchsorted(rows, self.query_gems_row)

    @property
    def atom_emb_dim(self):
        return self.atom_embs.shape[1]

    def __len__(self):
        return len(self.query_gems_row)

    def __getitem__(self, i):
        j = self.spec_idx[i]
        spec = self.spec_preproc(self.spectra[j], prec_mz=self.prec_mzs[j], augment=False, high_form=False)
        m = self.ref_mol_id[i]
        return {
            'spec': spec,
            'atom_embs': self.atom_embs[self.atom_offsets[m]:self.atom_offsets[m + 1]],
            'teacher_probs': self.teacher_probs[self.teacher_offsets[i]:self.teacher_offsets[i + 1]],
            'w_pair': self.w_pair[i],
        }


def collate_atom_pairs(items):
    """ Pads atoms to the longest molecule in the batch. Spectra are already padded by SpectrumPreprocessor. """
    B = len(items)
    A = max(len(it['teacher_probs']) for it in items)
    d = items[0]['atom_embs'].shape[1]
    atom_embs = np.zeros((B, A, d), dtype=items[0]['atom_embs'].dtype)
    teacher = np.zeros((B, A), dtype=np.float32)
    atom_mask = np.zeros((B, A), dtype=bool)
    for b, it in enumerate(items):
        n = len(it['teacher_probs'])
        atom_embs[b, :n] = it['atom_embs']
        teacher[b, :n] = it['teacher_probs']
        atom_mask[b, :n] = True
    return {
        'spec': torch.from_numpy(np.stack([it['spec'] for it in items])),
        'atom_embs': torch.from_numpy(atom_embs),
        'teacher_probs': torch.from_numpy(teacher),
        'atom_mask': torch.from_numpy(atom_mask),
        'w_pair': torch.tensor([it['w_pair'] for it in items], dtype=torch.float32),
    }


class AtomPairDataModule(pl.LightningDataModule):
    """
    Train/validation split by query spectrum: a seeded random `val_frac` of the queries (with all their pairs) is
    held out as fixed, unaugmented validation pairs.
    TODO: replace with MassSpecGym validation-fold pairs (the intended atom validation set).
    """

    def __init__(self, dataset: AtomPairDataset, batch_size: int, val_frac=0.02, seed=0, num_workers=0, logger=None):
        super().__init__()
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_workers = num_workers

        queries = np.unique(dataset.query_gems_row)
        rng = np.random.default_rng(seed)
        val_queries = rng.choice(queries, size=round(val_frac * len(queries)), replace=False)
        is_val = np.isin(dataset.query_gems_row, val_queries)
        self.train_subset = Subset(dataset, np.where(~is_val)[0])
        self.val_subset = Subset(dataset, np.where(is_val)[0]) if is_val.any() else None
        if logger:
            logger.info(f'Atom pairs: {len(self.train_subset)} train, {int(is_val.sum())} val '
                        f'({len(val_queries)} of {len(queries)} queries held out).')

    def train_dataloader(self):
        return DataLoader(self.train_subset, batch_size=self.batch_size, shuffle=True, drop_last=True,
                          num_workers=self.num_workers, collate_fn=collate_atom_pairs)

    def val_dataloader(self):
        if self.val_subset is None:
            return None
        return DataLoader(self.val_subset, batch_size=self.batch_size, shuffle=False, drop_last=False,
                          num_workers=self.num_workers, collate_fn=collate_atom_pairs)
