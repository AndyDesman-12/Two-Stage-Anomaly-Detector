"""Randomly split a folder of recordings (+ marker files) into train/ and test/.

Example:
    python split_dataset.py --src Dataset/Edited_plant/Solanum --dst Dataset/Edited_plant_split/Solanum
"""
import argparse
import os
import random
import shutil


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--src', required=True)
    p.add_argument('--dst', required=True)
    p.add_argument('--train-ratio', type=float, default=0.8)
    p.add_argument('--seed', type=int, help='random seed (the paper split used none)')
    args = p.parse_args()

    random.seed(args.seed)
    wavs = sorted(f for f in os.listdir(args.src) if f.endswith('.wav'))
    random.shuffle(wavs)
    n_train = int(args.train_ratio * len(wavs))
    for split, names in (('train', wavs[:n_train]), ('test', wavs[n_train:])):
        out = os.path.join(args.dst, split)
        os.makedirs(out, exist_ok=True)
        for name in names:
            base = name[:-4]
            shutil.copyfile(os.path.join(args.src, name), os.path.join(out, name))
            for marker in (base + '-events.txt', base + '.txt'):
                if os.path.exists(os.path.join(args.src, marker)):
                    shutil.copyfile(os.path.join(args.src, marker), os.path.join(out, marker))
                    break
        print(f'{split}: {len(names)} recordings -> {out}')


if __name__ == '__main__':
    main()
