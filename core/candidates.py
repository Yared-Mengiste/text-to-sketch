"""Append-only, atomic checkpoints retained at validation boundaries."""
from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import warnings
from pathlib import Path

import torch


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_manifest_records(path, *, repair=False):
    """Parse manifest.jsonl, tolerating only a torn final record.

    An interrupted append can leave an unterminated, unparsable last line. That record never
    finished registering, so it is ignored with a warning (its checkpoint is reported as an
    orphan). A malformed record anywhere else is corruption and still raises. With repair=True the
    torn fragment is removed and the file is left newline-terminated so the next append starts a
    fresh line instead of gluing onto the fragment.
    """
    path = Path(path)
    if not path.exists():
        return []
    data = path.read_bytes()
    lines = data.splitlines(keepends=True)
    records, offset = [], 0
    for number, line in enumerate(lines, 1):
        if line.strip():
            try:
                records.append(json.loads(line.decode()))
            except ValueError:
                if number != len(lines) or line.endswith(b'\n'):
                    raise
                warnings.warn(f'Ignoring torn final record in {path}', RuntimeWarning)
                if repair:
                    with path.open('r+b') as stream:
                        stream.truncate(offset)
                return records
        offset += len(line)
    if repair and data and not data.endswith(b'\n'):
        with path.open('ab') as stream:
            stream.write(b'\n')
    return records


def check_unregistered(directory):
    root = Path(directory) / 'candidates'
    manifest = root / 'manifest.jsonl'
    registered = {str(Path(row['path']).resolve()) for row in read_manifest_records(manifest)}
    # Process termination may leave either a published checkpoint or its temporary file.
    files = [*root.rglob('*.pt'), *root.rglob('.candidate-*')]
    orphaned = sorted(str(p.resolve()) for p in files if str(p.resolve()) not in registered)
    if orphaned:
        warnings.warn('Unregistered candidate files left by interrupted saves: ' + ', '.join(orphaned), RuntimeWarning)
    return orphaned


def retain_candidate(directory, model, *, config, training_origin, stage, stage_max_length,
                     epoch, step, validation_loss):
    if not isinstance(stage, str) or not stage or Path(stage).name != stage or stage in {'.', '..'}:
        raise ValueError('Stage name must be a filename')
    for value in (epoch, step):
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError('Candidate epoch and global step must be nonnegative integers')
    if not math.isfinite(validation_loss):
        raise ValueError('Candidate validation loss must be finite')
    if stage_max_length is not None and (
            isinstance(stage_max_length, bool) or not isinstance(stage_max_length, int) or stage_max_length < 2):
        raise ValueError('Candidate stage maximum length must be an integer of at least two')
    root = Path(directory).resolve() / 'candidates'
    path = root / stage / f'epoch-{epoch:04d}-step-{step:06d}.pt'
    path.parent.mkdir(parents=True, exist_ok=True)
    if os.path.lexists(path):
        raise FileExistsError('Candidate collision: ' + str(path))
    candidate_id = f'{stage}/epoch-{epoch:04d}-step-{step:06d}'
    payload = dict(model=model.state_dict(), config=dict(config), training_origin=training_origin,
                   epoch=epoch, step=step, global_step=step, candidate_id=candidate_id,
                   stage=stage, stage_max_length=stage_max_length,
                   metrics={'val/token_loss': validation_loss})
    fd, temporary = tempfile.mkstemp(prefix='.candidate-', dir=path.parent)
    os.close(fd)
    try:
        # PyTorch's path writer rejects hidden filenames; a stream retains atomic temp names.
        with open(temporary, 'wb') as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
        directory_fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    finally:
        os.unlink(temporary)
    record = dict(candidate_id=candidate_id, path=str(path), stage=stage, epoch=epoch,
                  global_step=step, stage_max_length=stage_max_length, sha256=sha256(path),
                  validation_loss=validation_loss)
    # Registration follows successful publication; an interruption leaves a reported orphan.
    manifest = root / 'manifest.jsonl'
    read_manifest_records(manifest, repair=True)
    with manifest.open('a') as stream:
        stream.write(json.dumps(record, allow_nan=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    return path
