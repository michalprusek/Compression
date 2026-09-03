from bench.datasets import mmdocir, realmmrag_slides, vidore_v3

PREPARERS = {
    vidore_v3.DATASET_NAME: vidore_v3.prepare,
    mmdocir.DATASET_NAME: mmdocir.prepare,
    realmmrag_slides.DATASET_NAME: realmmrag_slides.prepare,
}
