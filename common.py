"""Shared pieces: the autoencoder, signal loading, marker parsing and IoU."""
import os

import numpy as np
import torch.nn as nn
from scipy.io import wavfile
from scipy.signal import detrend

SEGMENT_SEC = 3.0  # every model works on 3-second segments


class Autoencoder(nn.Module):
    """Fully connected autoencoder: n -> 256 -> 64 -> 16 -> 64 -> 256 -> n."""

    def __init__(self, n):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n, 256), nn.ReLU(),
            nn.Linear(256, 64), nn.ReLU(),
            nn.Linear(64, 16), nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(16, 64), nn.ReLU(),
            nn.Linear(64, 256), nn.ReLU(),
            nn.Linear(256, n),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def load_signal(wav_path):
    """Read a WAV file, keep the first channel, detrend and z-score it."""
    sr, data = wavfile.read(wav_path)
    if data.ndim > 1:
        data = data[:, 0]
    data = detrend(data)
    return (data - np.mean(data)) / np.std(data), sr


def marker_path(wav_path):
    return wav_path[:-len('.wav')] + '-events.txt'


def read_markers(txt_path):
    """Return the (marker_id, time_sec) lines of a marker file, in file order."""
    markers = []
    with open(txt_path) as f:
        for line in f:
            if line.strip() and line[0].isdigit():
                m_id, m_time = line.split(',')
                markers.append((int(m_id), float(m_time)))
    return markers


def stimulus_regions(markers):
    """Pair each marker 1 (stimulus start) with the next marker 2 (end), in seconds."""
    regions, start = [], None
    for m_id, m_time in markers:
        if m_id == 1:
            start = m_time
        elif m_id == 2 and start is not None:
            regions.append((start, m_time))
            start = None
    return regions


def normal_regions(anomaly_regions, n):
    """Sample ranges outside the anomaly regions; the whole signal if there are none."""
    if not anomaly_regions:
        return [(0, n)]
    regions, last_end = [], 0
    for start, end in sorted(anomaly_regions):
        if last_end < start:
            regions.append((last_end, start))
        last_end = end
    if last_end < n:
        regions.append((last_end, n))
    return regions


def normal_segments(signal, anomaly_regions, seg_len):
    """Cut every full, non-overlapping segment that lies inside a normal region."""
    return [signal[i:i + seg_len]
            for s, e in normal_regions(anomaly_regions, len(signal))
            for i in range(s, e - seg_len + 1, seg_len)]


def gt_mask(regions_sec, sr, n):
    """Boolean mask of the ground-truth stimulus samples, clipped to the signal."""
    mask = np.zeros(n, dtype=bool)
    for start, end in regions_sec:
        s = max(0, min(n - 1, int(start * sr)))
        e = max(0, min(n - 1, int(end * sr)))
        mask[s:e] = True
    return mask


def iou(pred, gt):
    union = np.sum(pred | gt)
    if union == 0:
        return 1.0 if gt.sum() == 0 else 0.0
    return np.sum(pred & gt) / union


def wav_files(folder):
    return sorted(f for f in os.listdir(folder) if f.endswith('.wav'))
