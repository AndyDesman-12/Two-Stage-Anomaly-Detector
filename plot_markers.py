"""Plot every recording of a folder with its marked stimulus regions.

Example:
    python plot_markers.py --folder Dataset/Edited_plant_split/Dionaea/train --out plots/Dionaea
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import wavfile

from common import marker_path, read_markers, stimulus_regions, wav_files


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--folder', required=True)
    p.add_argument('--out', required=True, help='folder for the PNG plots')
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    for name in wav_files(args.folder):
        wav = os.path.join(args.folder, name)
        regions = stimulus_regions(read_markers(marker_path(wav))) if os.path.exists(marker_path(wav)) else []
        if not regions:
            print(f'skip {name}: no complete (1, 2) marker pair')
            continue
        sr, y = wavfile.read(wav)
        if y.ndim > 1:
            y = y[:, 0]
        if np.issubdtype(y.dtype, np.integer):
            y = y / -np.iinfo(y.dtype).min  # scale to [-1, 1) like librosa.load
        t =np.arange(len(y)) / sr

        fig, ax = plt.subplots(figsize=(10, 3))
        ax.plot(t, y, color='black', lw=0.8)
        for i, (start, end) in enumerate(regions):
            ax.axvline(start, color='red', ls='--', alpha=0.8, label='Start of stimulus' if i == 0 else None)
            ax.axvline(end, color='green', ls='--', alpha=0.8, label='End of stimulus' if i == 0 else None)
            ax.axvspan(start, end, color='orange', alpha=0.2, label='Stimulus region' if i == 0 else None)
        ax.set(title=f'{name} | marker pairs: {len(regions)}', xlabel='Time (s)', ylabel='Amplitude')
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, name[:-4] + '.png'), dpi=120)
        plt.close(fig)
    print(f'plots -> {args.out}')


if __name__ == '__main__':
    main()
