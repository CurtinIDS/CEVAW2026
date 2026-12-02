import numpy as np
import pandas as pd

seed = np.random.RandomState(12345)

df = pd.read_parquet("/mnt/data/cevaw/corpus_1998_to_2025_v8.parquet")

subsample = df.query("gender_swap_women > 0.5").sample(200, random_state=seed)

subsample = pd.concat([subsample, df[~df.index.isin(subsample.index)].query("gender_swap_men > 0.5").sample(200, random_state=seed)], verify_integrity=True)
subsample = pd.concat([subsample, df[~df.index.isin(subsample.index)].query("maybe_gendered > 0.5").sample(200, random_state=seed)], verify_integrity=True)
subsample = pd.concat([subsample, df[~df.index.isin(subsample.index)].sample(200, random_state=seed)], verify_integrity=True)

subsample= subsample.sample(frac=1, random_state=seed)  # shuffle the order

subsample = subsample.rename_axis("document_id").reset_index()[["document_id", "body"]]

subsample.to_csv("/mnt/data/cevaw/gender-swap-audit.csv")