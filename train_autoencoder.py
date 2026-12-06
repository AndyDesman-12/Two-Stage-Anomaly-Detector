"""Train one autoencoder on the normal parts of a folder of recordings.

Example:
    python train_autoencoder.py --train-dir Dataset/Edited_plant_split/Solanum/train --out Model/autoencoder/Solanum
writes Solanum.pth (weights) and Solanum.json (anomaly threshold).
"""
import argparse
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from common import (SEGMENT_SEC, Autoencoder, load_signal, marker_path, normal_segments,
                    read_markers, stimulus_regions, wav_files)


def shift_with_edge_pad(x, shift):
    """Shift a signal by `shift` samples and fill the gap with the edge value."""
    if shift > 0:
        return np.concatenate([np.full(shift, x[0]), x[:-shift]])
    if shift < 0:
        return np.concatenate([x[-shift:], np.full(-shift, x[-1])])
    return x


def build_training_set(folder, max_shift_sec=1.0):
    """Normal segments of every recording, plus one copy shifted by up to +-max_shift_sec."""
    segments = []
    for name in wav_files(folder):
        wav = os.path.join(folder, name)
        if not os.path.exists(marker_path(wav)):
            continue
        signal, sr = load_signal(wav)
        seg_len = int(SEGMENT_SEC * sr)
        regions = [(int(s * sr), int(e * sr)) for s, e in stimulus_regions(read_markers(marker_path(wav)))]
        segments += normal_segments(signal, regions, seg_len)

        max_shift = int(max_shift_sec * sr)
        shift = random.randint(-max_shift, max_shift)
        clip = lambda i: max(0, min(len(signal) - 1, i + shift))
        segments += normal_segments(shift_with_edge_pad(signal, shift),
                                    [(clip(s), clip(e)) for s, e in regions], seg_len)
    return np.array(segments, dtype=np.float32)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--train-dir', required=True, help='folder of .wav files with -events.txt markers')
    p.add_argument('--out', required=True, help='output path without extension, e.g. Model/autoencoder/Solanum')
    p.add_argument('--epochs', type=int, default=500)
    p.add_argument('--patience', type=int, default=20, help='early stopping patience (epochs)')
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--lr', type=float, default=1e-3)
    args = p.parse_args()

    segments = build_training_set(args.train_dir)
    print(f'{len(segments)} normal segments (original + shifted)')
    data = torch.from_numpy(segments)
    loader = DataLoader(TensorDataset(data), batch_size=args.batch_size, shuffle=True)

    model = Autoencoder(segments.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = nn.L1Loss()
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)

    best, bad_epochs = float('inf'), 0
    for epoch in range(args.epochs):
        model.train()
        total = 0.0
        for (x,) in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(x), x)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(x)
        avg = total / len(data)
        print(f'epoch {epoch + 1}/{args.epochs}  L1 loss {avg:.6f}')
        if avg < best:
            best, bad_epochs = avg, 0
            torch.save(model.state_dict(), args.out + '.pth')
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f'early stop at epoch {epoch + 1}')
                break
    print(f'best L1 loss {best:.4f}')

    # Threshold from the training segments with the last-epoch weights, as in the paper runs.
    # Note: the per-segment error here is the mean squared error, the same error the detectors use.
    model.eval()
    with torch.no_grad():
        errors = torch.mean((model(data) - data) ** 2, dim=1).numpy()
    threshold = float(np.mean(errors) + 3 * np.std(errors))
    with open(args.out + '.json', 'w') as f:
        json.dump({'threshold': threshold}, f)
    print(f'threshold (mean + 3 std) {threshold:.6f} -> {args.out}.json')


if __name__ == '__main__':
    main()
