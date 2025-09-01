
import argparse, os, random
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--labels', required=True, help='TSV: image_path	text')
parser.add_argument('--out', required=True)
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--val', type=float, default=0.1)
parser.add_argument('--test', type=float, default=0.1)
args = parser.parse_args()

random.seed(args.seed)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

with open(args.labels, 'r', encoding='utf-8') as f:
    lines = [l.strip() for l in f if l.strip()]
random.shuffle(lines)

n = len(lines)
ntest = int(n*args.test)
nval = int(n*args.val)

splits = {
    'test.tsv': lines[:ntest],
    'val.tsv': lines[ntest:ntest+nval],
    'train.tsv': lines[ntest+nval:]
}
for name, subset in splits.items():
    with open(out/name, 'w', encoding='utf-8') as f:
        for l in subset:
            f.write(l+'
')
print({k: len(v) for k,v in splits.items()})
