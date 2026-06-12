# SUJBOT benchmark — Experiment 1 report


## mmdocir


### scope=pooled

| model                   | arm           |   ndcg@10 |   ndcg@5 |   recall@10 |   recall@100 |   mrr@10 |   macro |   n_queries |
|:------------------------|:--------------|----------:|---------:|------------:|-------------:|---------:|--------:|------------:|
| nemotron-colembed-v2-8b | image         |    0.7182 |   0.7003 |      0.8077 |       0.9157 |   0.7071 |  0.7158 |        1658 |
| qwen3-vl-embedding-8b   | image         |    0.618  |   0.5981 |      0.7354 |       0.8651 |   0.5961 |  0.6163 |        1658 |
| qwen3-vl-embedding-8b   | text-provided |    0.5547 |   0.5307 |      0.6833 |       0.8177 |   0.5316 |  0.5467 |        1658 |
| qwen3-vl-embedding-8b   | text-docling  |    0.5213 |   0.5002 |      0.643  |       0.7694 |   0.4986 |  0.5034 |        1658 |
| qwen3-vl-embedding-8b   | text-mineru   |    0.5039 |   0.4827 |      0.6255 |       0.7647 |   0.4824 |  0.4933 |        1658 |

## vidore_v3


### scope=pooled

| model                 | arm           |   ndcg@10 |   ndcg@5 |   recall@10 |   recall@100 |   mrr@10 |    macro |   n_queries |
|:----------------------|:--------------|----------:|---------:|------------:|-------------:|---------:|---------:|------------:|
| qwen3-vl-embedding-8b | image         |    0.5723 |   0.5457 |      0.6228 |       0.8913 |   0.6769 | nan      |       14514 |
| qwen3-vl-embedding-8b | text-provided |    0.5309 |   0.5038 |      0.5878 |       0.8728 |   0.6349 |   0.5361 |       14514 |
| qwen3-vl-embedding-8b | text-docling  |    0.5041 |   0.4768 |      0.5628 |       0.8514 |   0.6071 | nan      |       14514 |
| qwen3-vl-embedding-8b | text-mineru   |    0.4605 |   0.4401 |      0.5091 |       0.7746 |   0.5746 |   0.4661 |       14514 |

### scope=subset

| model                   | arm           |   ndcg@10 |   ndcg@5 |   recall@10 |   recall@100 |   mrr@10 |   macro |   n_queries |
|:------------------------|:--------------|----------:|---------:|------------:|-------------:|---------:|--------:|------------:|
| nemotron-colembed-v2-8b | image         |    0.6314 |   0.6079 |      0.67   |       0.9165 |   0.738  |  0.636  |       14514 |
| qwen3-vl-embedding-8b   | image         |    0.5804 |   0.5532 |      0.6326 |       0.9009 |   0.6839 |  0.5846 |       14514 |
| qwen3-vl-embedding-8b   | text-provided |    0.532  |   0.5044 |      0.5893 |       0.8796 |   0.6353 |  0.5379 |       14514 |
| qwen3-vl-embedding-8b   | text-docling  |    0.5021 |   0.4742 |      0.5614 |       0.8579 |   0.6063 |  0.5093 |       14514 |
| qwen3-vl-embedding-8b   | text-mineru   |    0.4593 |   0.4385 |      0.5098 |       0.7793 |   0.573  |  0.4659 |       14514 |

## Per-language (vidore_v3, best image vs best text arms, subset scope)

- **qwen3-vl-embedding-8b / image**: english=0.5985, french=0.578, german=0.5642, italian=0.5783, portuguese=0.5807, spanish=0.5827
- **qwen3-vl-embedding-8b / text-docling**: english=0.5178, french=0.499, german=0.4897, italian=0.5005, portuguese=0.5027, spanish=0.503
- **qwen3-vl-embedding-8b / text-provided**: english=0.5447, french=0.5318, german=0.5211, italian=0.5287, portuguese=0.5308, spanish=0.5347
- **nemotron-colembed-v2-8b / image**: english=0.6393, french=0.6312, german=0.625, italian=0.6303, portuguese=0.6294, spanish=0.6332
- **qwen3-vl-embedding-8b / text-mineru**: english=0.4707, french=0.4611, german=0.4477, italian=0.4572, portuguese=0.4583, spanish=0.4609

## Significance (paired Fisher randomization, ranx)



#### qwen3-vl-embedding-8b / mmdocir / scope=pooled
```
#    Model          NDCG@10    Recall@10    MRR@10
---  -------------  ---------  -----------  --------
a    image          0.618ᵇᶜᵈ   0.735ᵇᶜᵈ     0.596ᵇᶜᵈ
b    text-provided  0.555ᶜᵈ    0.683ᶜᵈ      0.532ᶜᵈ
c    text-docling   0.521ᵈ     0.643        0.499
d    text-mineru    0.504      0.625        0.482
```





#### qwen3-vl-embedding-8b / vidore_v3 / scope=pooled
```
#    Model          NDCG@10    Recall@10    MRR@10
---  -------------  ---------  -----------  --------
a    text-docling   0.504ᵈ     0.563ᵈ       0.607ᵈ
b    image          0.572ᵃᶜᵈ   0.623ᵃᶜᵈ     0.677ᵃᶜᵈ
c    text-provided  0.531ᵃᵈ    0.588ᵃᵈ      0.635ᵃᵈ
d    text-mineru    0.461      0.509        0.575
```



#### qwen3-vl-embedding-8b / vidore_v3 / scope=subset
```
#    Model          NDCG@10    Recall@10    MRR@10
---  -------------  ---------  -----------  --------
a    image          0.580ᵇᶜᵈ   0.633ᵇᶜᵈ     0.684ᵇᶜᵈ
b    text-docling   0.502ᵈ     0.561ᵈ       0.606ᵈ
c    text-provided  0.532ᵇᵈ    0.589ᵇᵈ      0.635ᵇᵈ
d    text-mineru    0.459      0.510        0.573
```


#### models on vidore_v3 / image / scope=subset
```
#    Model                    NDCG@10    Recall@10    MRR@10
---  -----------------------  ---------  -----------  --------
a    qwen3-vl-embedding-8b    0.580      0.633        0.684
b    nemotron-colembed-v2-8b  0.631ᵃ     0.670ᵃ       0.738ᵃ
```


#### models on mmdocir / image / scope=pooled
```
#    Model                    NDCG@10    Recall@10    MRR@10
---  -----------------------  ---------  -----------  --------
a    qwen3-vl-embedding-8b    0.618      0.735        0.596
b    nemotron-colembed-v2-8b  0.718ᵃ     0.808ᵃ       0.707ᵃ
```


## MinerU empty-page sensitivity

### mmdocir
```
queries with all gold pages non-empty in mineru: 1596
            image: ndcg@10 = 0.6153  recall@10 = 0.7349
    text-provided: ndcg@10 = 0.5523  recall@10 = 0.6834
     text-docling: ndcg@10 = 0.5228  recall@10 = 0.6472
      text-mineru: ndcg@10 = 0.5194  recall@10 = 0.6456
```
### vidore_v3
```
queries with all gold pages non-empty in mineru: 12288
     text-docling: ndcg@10 = 0.5219  recall@10 = 0.5919
            image: ndcg@10 = 0.5952  recall@10 = 0.6582
    text-provided: ndcg@10 = 0.5496  recall@10 = 0.6192
      text-mineru: ndcg@10 = 0.4990  recall@10 = 0.5631
```