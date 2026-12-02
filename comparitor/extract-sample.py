import csv
from pathlib import Path
import itertools
import random

import numpy as np
import pandas as pd

import comparitor

rs = np.random.RandomState(seed=123456)

df = pd.read_parquet("/mnt/data/cevaw/corpus_1998_to_2025_v8.parquet")

bins = np.linspace(df["emotionality"].min(), df["emotionality"].max(), 150)

idx = np.digitize(df["emotionality"], bins, right=True)

sample = []
for i in range(len(bins)):
    indices = np.nonzero(idx == i)[0]
    if len(indices):
        sample.append(df.iloc[indices].sample(1, random_state=rs))

sample = pd.concat(sample)
print("Sum of emotionality:", sample["emotionality"].sum(), "[must equal 260.53101698560505]")

sample.to_parquet("/mnt/data/cevaw/corpus_1998_to_2025_v8-emotionality-subset.parquet")

corpus = [{"id": row.Index, "text": row.body} for row in sample.itertuples()]
excerpts = comparitor.build_excerpts(corpus)

print(f"Constructed {len(excerpts)} excerpts")

pairs = list(itertools.permutations(excerpts, 2))
random.shuffle(pairs)

path = Path(__file__).parent / "emotionality-audit.csv"
print(path)
with open(path, "w") as f:
    writer = csv.writer(f)
    writer.writerow(["source_id_A", "excerpt_id_A", "text A", "source_id_B", "excerpt_id_B", "text B", "winner"])

    for (a, b) in pairs[:len(excerpts) * 10]:
        writer.writerow([a["source_id"], a["excerpt_id"], a["text"], b["source_id"], b["excerpt_id"], b["text"]])







