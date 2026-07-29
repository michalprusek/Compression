"""Print how many distractor-manifest pages are not yet on disk (0 = pool is complete).

Used by scripts/_c2_chain.sh as its wait condition. Counting files in pages/ is the wrong
test: the re-render finishes whole zips while the original manifest stopped mid-zip at a page
target, so the directory legitimately holds more files than the manifest lists.
"""

import os

import pandas as pd

ROOT = "data/datasets/r1_distractors"
df = pd.read_parquet(f"{ROOT}/corpus.parquet")
print(sum(1 for p in df.image_path if not os.path.exists(os.path.join(ROOT, p))))
