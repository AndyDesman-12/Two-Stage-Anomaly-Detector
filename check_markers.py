"""Report marker problems in a folder: missing marker files, files with one marker ID,
and files with more than one stimulus (several marker 1 and marker 2 lines).

Example:
    python check_markers.py --folder Dataset/Edited_nonplant
"""
import argparse
import os
from collections import Counter

from common import read_markers


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--folder', required=True)
    args = p.parse_args()

    missing, one_id, multi = [], [], []
    for wav in sorted(f for f in os.listdir(args.folder) if f.endswith('.wav')):
        base = os.path.join(args.folder, wav[:-4])
        txt = next((m for m in (base + '-events.txt', base + '.txt') if os.path.exists(m)), None)
        if txt is None:
            missing.append(wav)
            continue
        counts = Counter(m_id for m_id, _ in read_markers(txt))
        if len(counts) == 1:
            one_id.append(f'{wav} (only ID {next(iter(counts))})')
        if counts[1] > 1 and counts[2] > 1:
            multi.append(f'{wav} ({counts[1]} x ID 1, {counts[2]} x ID 2)')

    for title, items in (('no marker file', missing), ('one marker ID only', one_id),
                         ('more than one stimulus', multi)):
        print(f'\n{title}: {len(items)}')
        for item in items:
            print(f'  {item}')


if __name__ == '__main__':
    main()
