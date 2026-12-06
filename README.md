# Two-Stage Anomaly Detector for Plant Electrophysiological Signals

Code for the HNICEM 2025 paper **"Dynamic Two-Stage Autoencoder Selection for Robust Anomaly
Detection in Plant Electrophysiological Signal"**.

A single autoencoder trained on all plant species finds the stimulus region in only 17% of the
recordings. Species-specific autoencoders work well for some species and fail for others, and a
new recording usually comes without a species label. The two-stage detector keeps a library of
species-specific autoencoders and picks the right ones for each recording:

1. **Stage 1 (model selection).** Every encoder in the library embeds the normal segments of the
   recording. The species are ranked by the similarity between these embeddings and the species
   signature (the mean latent embedding of its normal training segments).
2. **Stage 2 (detection).** The top-k autoencoders reconstruct every 3-second segment. A segment is
   anomalous when its reconstruction error exceeds the threshold of that model (mean + 3 std of the
   errors on normal training segments). The detections of the k models are joined with a logical OR.

<p align="center">
  <img src="figures/two_stage_pipeline.png" alt="Overview of the dynamic two-stage detection pipeline" width="900">
</p>

*Overview of the dynamic two-stage detection pipeline (top-2). The similarity scores in the figure are
for illustration only. The code supports Euclidean, cosine and Manhattan similarity; the Results
section states which one gives the paper numbers.*

## Network structure

<p align="center">
  <img src="figures/network_structure.png" alt="Autoencoder network structure" width="750">
</p>

Every model in the library is the same fully connected autoencoder ([common.py](common.py)). The input
is one 3-second segment, so n = 3 s x sampling rate; the recordings are sampled at 10 kHz, so
n = 30,000 for all released models. The encoder output (16 values) is the latent embedding used for
model selection in stage 1.

| Part    | Layer          | Output size | Parameters (n = 30,000) |
|---------|----------------|------------:|------------------------:|
| Input   | 3 s segment    | n           |                         |
| Encoder | Linear + ReLU  | 256         | 7,680,256               |
| Encoder | Linear + ReLU  | 64          | 16,448                  |
| Encoder | Linear + ReLU  | **16 (latent)** | 1,040               |
| Decoder | Linear + ReLU  | 64          | 1,088                   |
| Decoder | Linear + ReLU  | 256         | 16,640                  |
| Decoder | Linear         | n           | 7,710,000               |
|         | **Total**      |             | **15,425,472**          |

## Results

IoU between the detected and the marked stimulus region, averaged over recordings, and the share of
recordings with IoU >= 0.5. These numbers come from `twostage_detector.py` and
`evaluate_autoencoder.py` with the released models and match the paper.

| Method                          | Seen species IoU | Seen IoU >= 0.5 | Unseen species IoU | Unseen IoU >= 0.5 |
|---------------------------------|-----------------:|----------------:|-------------------:|------------------:|
| Single model on all species     | 0.2289           | 17.27%          | 0.1869             | 16.67%            |
| Two-stage, top-1                | 0.6147           | 69.72%          |                    |                   |
| **Two-stage, top-2 (default)**  | **0.6438**       | **77.98%**      | **0.7095**         | **83.33%**        |
| Two-stage, top-3                | 0.5578           | 63.30%          |                    |                   |
| Two-stage, top-4                | 0.5287           | 54.13%          |                    |                   |

Seen species: 109 recordings of the 9 library species and Melissa. Unseen species: 6 recordings of
Dionaea, Mimosa, Origanum and Polypodiopsida, species with no model in the library. The paper tables
were produced with the Euclidean similarity (`--metric euclidean`, the default). With
`--metric cosine` the top-2 result is 0.5691 IoU and 60.55% on seen species.

## Installation

```bash
git clone https://github.com/AndyDesman-12/Two-Stage-Anomaly-Detector.git
cd Two-Stage-Anomaly-Detector
pip install -r requirements.txt
```

Tested with Python 3.11, PyTorch 2.14, NumPy 2.4, SciPy 1.16 and Matplotlib 3.10. Everything runs on
the CPU.

## Data and pretrained models

The recordings come from the open library of plant electrophysiological responses by
[Madariaga et al. (2024)](https://doi.org/10.1080/15592324.2024.2310977)
([PubMed](https://pubmed.ncbi.nlm.nih.gov/38493508/)). Each recording is a `.wav` file with a
`-events.txt` marker file: marker `1` is the start and marker `2` the end of a stimulus.

The pretrained models (`<Species>.pth`, `<Species>.json` with the threshold,
`<Species>_mean_latent.pt` with the signature, and `nonplant.*` for the single-model baseline) are in
this [Google Drive folder](https://drive.google.com/drive/folders/14C6k5QcEKaQT_Obbb465hgUancQReZoD?usp=sharing).

The scripts take every path as an argument. The commands below assume this layout:

```
Dataset/
  Edited_plant/<Species>/                  # recordings of one species
  Edited_plant_split/<Species>/{train,test}/
  Edited_nonplant_split/{train,test}/      # pooled recordings of the seen species
  Unseen/test/                             # recordings of the unseen species
Model/autoencoder/                         # pretrained models
```

## Usage

| Script                    | What it does                                                        |
|---------------------------|---------------------------------------------------------------------|
| `check_markers.py`        | Lists recordings with a missing marker file, one marker ID, or several stimuli |
| `plot_markers.py`         | Plots each recording with its marked stimulus regions                |
| `split_dataset.py`        | Splits a species folder 80/20 into `train/` and `test/`              |
| `train_autoencoder.py`    | Trains one autoencoder and saves its threshold                       |
| `extract_mean_latent.py`  | Saves the species signature (mean latent embedding)                  |
| `twostage_detector.py`    | Runs the two-stage detector and reports IoU                          |
| `evaluate_autoencoder.py` | Evaluates one autoencoder alone (the single-model baseline)         |
| `common.py`               | Shared code: autoencoder, preprocessing, marker parsing, IoU        |

**Reproduce the paper with the pretrained models:**

```bash
# two-stage detector, seen species (Table III: change --k to 1, 3 or 4)
python twostage_detector.py --k 2 \
    --folders Dataset/Edited_nonplant_split/train Dataset/Edited_nonplant_split/test

# two-stage detector, unseen species, with one plot per recording
python twostage_detector.py --k 2 --folders Dataset/Unseen/test --plot-dir plots/unseen

# single-model baseline
python evaluate_autoencoder.py --model Model/autoencoder/nonplant \
    --folders Dataset/Edited_nonplant_split/train Dataset/Edited_nonplant_split/test
```

`twostage_detector.py` prints the IoU of each selected model and of the combined detection for every
recording, a summary per folder, and writes all scores to `two_stage_results.json`.

**Train the library from scratch** (repeat for each species):

```bash
python split_dataset.py --src Dataset/Edited_plant/Solanum --dst Dataset/Edited_plant_split/Solanum --seed 0
python train_autoencoder.py --train-dir Dataset/Edited_plant_split/Solanum/train --out Model/autoencoder/Solanum
python extract_mean_latent.py --model Model/autoencoder/Solanum \
    --folders Dataset/Edited_plant_split/Solanum/train Dataset/Edited_plant_split/Solanum/test
```

The single-model baseline is trained the same way on the pooled folder:
`python train_autoencoder.py --train-dir Dataset/Edited_nonplant_split/train --out Model/autoencoder/nonplant`.

Training details: signals are detrended and z-scored, cut into non-overlapping 3-second segments,
and only segments outside the marked stimulus are used. Each recording is added a second time with a
random time shift of up to 1 s. The autoencoder (see Network structure) is trained with the L1 loss, Adam (lr 1e-3), batch size 16, for up to 500 epochs with early stopping
after 20 epochs without improvement. The paper splits and training runs used no fixed random seed,
so a retrained library gives slightly different numbers.

## Citation

```bibtex
@inproceedings{lo2025twostage,
  title     = {Dynamic Two-Stage Autoencoder Selection for Robust Anomaly Detection in Plant Electrophysiological Signal},
  author    = {Lo, Andy Desman and Furqon, Elvin Nur and Islam, Junaidul and Farady, Isack and Concepcion II, Ronnie and Lin, Chih-Yang},
  booktitle = {IEEE International Conference on Humanoid, Nanotechnology, Information Technology, Communication and Control, Environment, and Management (HNICEM)},
  year      = {2025}
}
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
