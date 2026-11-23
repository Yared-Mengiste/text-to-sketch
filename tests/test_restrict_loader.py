import unittest
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader, Dataset

from dataloaders import TokenBudgetBatchSampler
from evals.selection_common import restrict_loader


class _Dataset(Dataset):
    def __init__(self, lengths):
        self.lengths = list(lengths)
        self.index = [SimpleNamespace(sample_id=f's{i}') for i in range(len(lengths))]

    def __len__(self):
        return len(self.lengths)

    def __getitem__(self, item):
        return item


def _collate(items):
    return items


def _manifest(ids):
    return {'samples': [{'sample_id': f's{i}'} for i in ids]}


class RestrictLoaderTest(unittest.TestCase):
    def test_token_budget_loader_keeps_token_cap_over_frozen_subset(self):
        lengths = [4096, 4096, 4096, 1024, 1024, 1024, 1024, 512]
        dataset = _Dataset(lengths)
        sampler = TokenBudgetBatchSampler(lengths, max_tokens=4096, max_batch_size=8, shuffle=False)
        loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=_collate)
        self.assertIsNone(loader.batch_size)
        frozen = [0, 1, 2, 4, 5, 7]
        restricted = restrict_loader(loader, _manifest(frozen))
        batches = list(restricted)
        self.assertEqual(sorted(i for b in batches for i in b), sorted(frozen))
        for batch in batches:
            self.assertLessEqual(max(lengths[i] for i in batch) * len(batch), 4096)
            self.assertLessEqual(len(batch), 8)
        # Every 4096-token drawing is alone: the cap is not replaced by a fixed batch of eight.
        self.assertTrue(all(len(b) == 1 for b in batches if lengths[b[0]] == 4096))

    def test_fixed_batch_size_loader_is_unchanged(self):
        dataset = _Dataset([10] * 6)
        loader = DataLoader(dataset, batch_size=4, collate_fn=_collate)
        restricted = restrict_loader(loader, _manifest([0, 1, 2, 3, 4]))
        self.assertEqual([len(b) for b in restricted], [4, 1])


if __name__ == '__main__':
    unittest.main()
