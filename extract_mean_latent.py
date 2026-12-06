"""Compute the mean latent embedding (species signature) of a trained autoencoder.

The encoder embeds every normal segment of the given folders; the mean is saved as
<model>_mean_latent.pt. Example:
    python extract_mean_latent.py --model Model/autoencoder/Solanum \
        --folders Dataset/Edited_plant_split/Solanum/train Dataset/Edited_plant_split/Solanum/test
"""
import argparse
import os

import numpy as np
import torch

from common import (SEGMENT_SEC, Autoencoder, load_signal, marker_path, normal_segments,
                    read_markers, stimulus_regions, wav_files)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', required=True, help='model path without extension')
    p.add_argument('--folders', nargs='+', required=True)
    args = p.parse_args()

    state = torch.load(args.model + '.pth')
    model = Autoencoder(state['encoder.0.weight'].shape[1])
    model.load_state_dict(state)
    model.eval()

    segments = []
    for folder in args.folders:
        for name in wav_files(folder):
            wav = os.path.join(folder, name)
            if not os.path.exists(marker_path(wav)):
                continue
            signal, sr = load_signal(wav)
            regions = [(int(s * sr), int(e * sr)) for s, e in stimulus_regions(read_markers(marker_path(wav)))]
            segments += normal_segments(signal, regions, int(SEGMENT_SEC * sr))
    if not segments:
        raise SystemExit('no normal segments found')

    with torch.no_grad():
        mean_latent = model.encoder(torch.from_numpy(np.array(segments, dtype=np.float32))).mean(dim=0)
    out = args.model + '_mean_latent.pt'
    torch.save(mean_latent, out)
    print(f'{len(segments)} segments -> {out}')


if __name__ == '__main__':
    main()
