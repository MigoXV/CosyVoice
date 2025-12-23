import argparse
import logging
from tqdm import tqdm
from pathlib import Path


logger = logging.getLogger()


def main():
    utt2wav, utt2text, utt2spk, spk2utt = {}, {}, {}, {}
    src_dir = Path(args.src_dir)
    des_dir = Path(args.des_dir)
    with open(src_dir / "TRANS.txt", "r") as f:
        lines = f.readlines()[1:]
        lines = [l.split('\t') for l in lines]
    for wav, spk, content in tqdm(lines):
        wav, spk, content = wav.strip(), spk.strip(), content.strip()
        content = content.replace('[FIL]', '')
        content = content.replace('[SPK]', '')
        wav = src_dir / spk / wav
        if not wav.exists():
            continue
        utt = wav.stem
        utt2wav[utt] = wav
        utt2text[utt] = content
        utt2spk[utt] = spk
        if spk not in spk2utt:
            spk2utt[spk] = []
        spk2utt[spk].append(utt)

    with open(des_dir / "wav.scp", 'w') as f:
        for k, v in utt2wav.items():
            f.write('{} {}\n'.format(k, v))
    with open(des_dir / "text", 'w') as f:
        for k, v in utt2text.items():
            f.write('{} {}\n'.format(k, v))
    with open(des_dir / "utt2spk", 'w') as f:
        for k, v in utt2spk.items():
            f.write('{} {}\n'.format(k, v))
    with open(des_dir / "spk2utt", 'w') as f:
        for k, v in spk2utt.items():
            f.write('{} {}\n'.format(k, ' '.join(v)))
    return


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--src_dir',
                        type=str)
    parser.add_argument('--des_dir',
                        type=str)
    args = parser.parse_args()
    main()
