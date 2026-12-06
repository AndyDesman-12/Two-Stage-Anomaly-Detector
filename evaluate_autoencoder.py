"""Evaluate one autoencoder (no model selection) on one or more folders.

This is the "single generalized model" baseline of the paper. Example:
    python evaluate_autoencoder.py --model Model/autoencoder/nonplant \
        --folders Dataset/Edited_nonplant_split/train Dataset/Edited_nonplant_split/test
"""
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import SEGMENT_SEC, Autoencoder, gt_mask, iou, load_signal, marker_path, read_markers, wav_files


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', required=True, help='model path without extension (needs .pth and .json)')
    p.add_argument('--folders', nargs='+', required=True)
    p.add_argument('--plot-dir', help='save one detection plot per recording here')
    args = p.parse_args()

    state = torch.load(args.model + '.pth')
    model = Autoencoder(state['encoder.0.weight'].shape[1])
    model.load_state_dict(state)
    model.eval()
    with open(args.model + '.json') as f:
        threshold = json.load(f)['threshold']
    if args.plot_dir:
        os.makedirs(args.plot_dir, exist_ok=True)

    ious = []
    for folder in args.folders:
        for name in wav_files(folder):
            wav = os.path.join(folder, name)
            if not os.path.exists(marker_path(wav)):
                print(f'skip {name}: no marker file')
                continue
            # One stimulus per file: the last marker 1 and the last marker 2 (as in the paper runs).
            markers = dict(read_markers(marker_path(wav)))
            if 1 not in markers or 2 not in markers:
                print(f'skip {name}: needs marker 1 and 2')
                continue

            signal, sr = load_signal(wav)
            seg_len = int(SEGMENT_SEC * sr)
            n_seg = len(signal) // seg_len
            trimmed = signal[:n_seg * seg_len]
            segments = trimmed.reshape(n_seg, seg_len)
            with torch.no_grad():
                recon = model(torch.from_numpy(segments).float()).numpy()
            errors = np.mean((segments - recon) ** 2, axis=1)
            pred = np.repeat(errors > threshold, seg_len)
            gt = gt_mask([(markers[1], markers[2])], sr, len(trimmed))
            score = iou(pred, gt)
            ious.append(score)
            print(f'{name}  IoU {score:.3f}')

            if args.plot_dir:
                t = np.arange(len(trimmed)) / sr
                fig, (a, b) = plt.subplots(2, 1, figsize=(16, 6), height_ratios=[2, 1], sharex=True)
                a.plot(t, trimmed, lw=0.8, label='Signal')
                a.fill_between(t, trimmed.min(), trimmed.max(), where=pred, color='red', alpha=0.2, label='Detected')
                a.fill_between(t, trimmed.min(), trimmed.max(), where=gt, color='green', alpha=0.2, label='Ground truth')
                a.set_ylabel('Normalized amplitude')
                a.legend()
                b.bar(np.arange(n_seg) * SEGMENT_SEC, errors, width=SEGMENT_SEC, align='edge', label='Reconstruction error')
                b.axhline(threshold, color='red', ls='--', label='Threshold')
                b.set_xlabel('Time (s)')
                b.legend()
                fig.suptitle(f'{name}  IoU {score:.3f}')
                fig.tight_layout()
                fig.savefig(os.path.join(args.plot_dir, name[:-4] + '.png'), dpi=120)
                plt.close(fig)

    ious = np.array(ious)
    print(f'\n{len(ious)} files  mean IoU {ious.mean():.4f}  IoU >= 0.5: {np.mean(ious >= 0.5) * 100:.2f}%')


if __name__ == '__main__':
    main()
