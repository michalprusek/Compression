from bench.datasets import mmdocir, sujb, vidore_v3

PREPARERS = {
    vidore_v3.DATASET_NAME: vidore_v3.prepare,
    mmdocir.DATASET_NAME: mmdocir.prepare,
    sujb.DATASET_NAME: sujb.prepare,
}
