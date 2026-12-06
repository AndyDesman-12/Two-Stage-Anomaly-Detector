"""Dynamic two-stage anomaly detection with a library of species-specific autoencoders.

Stage 1 embeds the normal segments of a recording with every encoder in the library and
ranks the species by the similarity to their mean latent embedding. Stage 2 runs the top-k
autoencoders on the full recording and joins their detections with a logical OR.

Example (seen species, top-2):
    python twostage_detector.py --folders Dataset/Edited_nonplant_split/train Dataset/Edited_nonplant_split/test
"""
import argparse
import json
import os
from collections import defaultdict

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from common import (SEGMENT_SEC, Autoencoder, gt_mask, iou, load_signal, marker_path, normal_segments,
                    read_markers, stimulus_regions, wav_files)

SPECIES = ['Araucaria', 'Cyperus', 'Hedera', 'Mentha', 'Ocimum', 'Plectranthus', 'Ruta', 'Salvia', 'Solanum']


def similarity(latents, mean, metric):
    """Similarity of each latent row to the mean embedding (higher = closer)."""
    if metric == 'cosine':
        return F.cosine_similarity(latents, mean.unsqueeze(0), dim=1)
    p = {'euclidean': 2, 'manhattan': 1}[metric]
    return 1 / (1 + torch.cdist(latents, mean.unsqueeze(0), p=p).squeeze(1))


class TwoStageAnomalyDetector:
    def __init__(self, model_dir, species):
        self.models, self.embeddings, self.thresholds = {}, {}, {}
        for s in species:
            base = os.path.join(model_dir, s)
            paths = [base + '.pth', base + '_mean_latent.pt', base + '.json']
            if not all(map(os.path.exists, paths)):
                print(f'skip {s}: missing one of {paths}')
                continue
            state = torch.load(paths[0])
            model = Autoencoder(state['encoder.0.weight'].shape[1])
            model.load_state_dict(state)
            model.eval()
            self.models[s] = model
            self.embeddings[s] = torch.load(paths[1])
            with open(paths[2]) as f:
                self.thresholds[s] = json.load(f)['threshold']
        print(f'loaded {len(self.models)} species models: {", ".join(self.models)}')

    @torch.no_grad()
    def rank_species(self, signal, sr, regions_sec, metric):
        """Stage 1: mean similarity of the normal segments to each species signature."""
        # Note: the normal segments are taken outside the marked stimulus when markers exist.
        regions = [(int(s * sr), int(e * sr)) for s, e in regions_sec]
        segs = normal_segments(signal, regions, int(SEGMENT_SEC * sr))
        if not segs:
            return {}
        x = torch.from_numpy(np.array(segs, dtype=np.float32))
        scores = {s: similarity(m.encoder(x), self.embeddings[s], metric).mean().item()
                  for s, m in self.models.items()}
        return dict(sorted(scores.items(), key=lambda kv: kv[1], reverse=True))

    @torch.no_grad()
    def detect(self, segments, species):
        """Stage 2: segments whose reconstruction error exceeds the species threshold."""
        recon = self.models[species](torch.from_numpy(segments).float()).numpy()
        errors = np.mean((segments - recon) ** 2, axis=1)
        return errors > self.thresholds[species]

    def run(self, wav, k, metric):
        signal, sr = load_signal(wav)
        has_markers = os.path.exists(marker_path(wav))
        regions = stimulus_regions(read_markers(marker_path(wav))) if has_markers else []

        scores = self.rank_species(signal, sr, regions, metric)
        if not scores:
            return None
        top_k = list(scores)[:k]

        seg_len = int(SEGMENT_SEC * sr)
        n_seg = len(signal) // seg_len
        trimmed = signal[:n_seg * seg_len]
        segments = trimmed.reshape(n_seg, seg_len)
        flags = {s: self.detect(segments, s) for s in top_k}
        masks = {s: np.repeat(f, seg_len) for s, f in flags.items()}
        masks['Combined'] = np.any(list(masks.values()), axis=0)

        gt = gt_mask(regions, sr, len(trimmed)) if regions else None
        return {
            'similarities': scores,
            'top_k': top_k,
            'anomaly_segments': {s: np.flatnonzero(f).tolist() for s, f in flags.items()},
            'iou': {s: float(iou(m, gt)) for s, m in masks.items()} if gt is not None else None,
            '_plot': (trimmed, sr, masks, gt),
        }


def plot(result, title, path):
    trimmed, sr, masks, gt = result['_plot']
    t = np.arange(len(trimmed)) / sr
    lo, hi = trimmed.min(), trimmed.max()
    colors = ['red', 'blue', 'orange', 'purple', 'brown']
    fig, axes = plt.subplots(len(masks), 1, figsize=(20, 3 * len(masks)), sharex=True, squeeze=False)
    for i, (ax, (name, mask)) in enumerate(zip(axes[:, 0], masks.items())):
        ax.plot(t, trimmed, lw=0.8)
        label = 'Combined (OR)' if name == 'Combined' else f'Top {i + 1}: {name}'
        ax.fill_between(t, lo, hi, where=mask, color=colors[i % len(colors)], alpha=0.22, label=label)
        if gt is not None:
            ax.fill_between(t, lo, hi, where=gt, color='green', alpha=0.17, label='Ground truth')
        ax.set_ylabel('Normalized amplitude')
        ax.legend(loc='upper right')
    axes[-1, 0].set_xlabel('Time (s)')
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def summarize(results, label):
    scores = defaultdict(list)
    for r in results.values():
        for key, value in (r['iou'] or {}).items():
            scores[key].append(value)
    if not scores:
        print(f'\n[{label}] no files with ground truth')
        return
    print(f'\n[{label}] {len(scores["Combined"])} files with ground truth')
    for key in sorted(scores, key=lambda s: s == 'Combined'):
        v = np.array(scores[key])
        print(f'  {key:13s} mean IoU {v.mean():.4f}   IoU >= 0.5: {np.mean(v >= 0.5) * 100:6.2f}% '
              f'({np.sum(v >= 0.5)}/{len(v)})')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--folders', nargs='+', required=True, help='folders of .wav recordings to evaluate')
    p.add_argument('--model-dir', default='Model/autoencoder')
    p.add_argument('--species', nargs='+', default=SPECIES, help='species models in the library')
    p.add_argument('--k', type=int, default=2, help='number of models selected in stage 1')
    p.add_argument('--metric', default='euclidean', choices=['euclidean', 'cosine', 'manhattan'])
    p.add_argument('--out', default='two_stage_results.json')
    p.add_argument('--plot-dir', help='save one detection plot per recording here')
    args = p.parse_args()

    detector = TwoStageAnomalyDetector(args.model_dir, args.species)
    if args.plot_dir:
        os.makedirs(args.plot_dir, exist_ok=True)

    # Keyed by file name: a recording stored in two folders is counted once.
    all_results = {}
    for folder in args.folders:
        results = {}
        for name in wav_files(folder):
            r = detector.run(os.path.join(folder, name), args.k, args.metric)
            if r is None:
                print(f'skip {name}: no normal segment')
                continue
            results[name] = r
            ious = ' '.join(f'{s}={v:.3f}' for s, v in (r['iou'] or {}).items())
            print(f'{name}  top-{args.k}: {r["top_k"]}  IoU {ious or "n/a (no markers)"}')
            if args.plot_dir:
                plot(r, f'{name}  IoU {r["iou"]["Combined"]:.3f}' if r['iou'] else name,
                     os.path.join(args.plot_dir, name[:-4] + '.png'))
        summarize(results, folder)
        all_results.update(results)
    if len(args.folders) > 1:
        summarize(all_results, 'all folders')

    with open(args.out, 'w') as f:
        json.dump({n: {k: v for k, v in r.items() if k != '_plot'} for n, r in all_results.items()}, f, indent=2)
    print(f'\nresults -> {args.out}')


if __name__ == '__main__':
    main()
