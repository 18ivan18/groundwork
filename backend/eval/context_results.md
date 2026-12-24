# Evidence that reaches the model

Written by `eval/run_context_eval.py` on `questions.jsonl`: 108 answerable questions, index `window-400-header`, corpora `corpora-v1`. When this ran, the app re-ranked 20 and gave the model 6. Times are for the whole search on a laptop.

| Re-ranked | Passages | Context recall | All evidence | Same, several facts | Context precision | Passage tokens (about) | Median time |
|---|---|---|---|---|---|---|---|
| 20 | 4 | 0.843 | 88/108 | 5/11 | 0.749 | 1,271 | 528 ms |
| 20 | 6 | 0.852 | 89/108 | 5/11 | 0.739 | 1,927 | 528 ms |
| 20 | 8 | 0.903 | 96/108 | 8/11 | 0.736 | 2,580 | 528 ms |
| 20 | 10 | 0.917 | 98/108 | 9/11 | 0.734 | 3,270 | 528 ms |
| 20 | 12 | 0.921 | 99/108 | 10/11 | 0.732 | 3,943 | 528 ms |
| 40 | 4 | 0.852 | 89/108 | 5/11 | 0.755 | 1,262 | 1038 ms |
| 40 | 6 | 0.870 | 91/108 | 5/11 | 0.745 | 1,931 | 1038 ms |
| 40 | 8 | 0.903 | 96/108 | 8/11 | 0.738 | 2,601 | 1038 ms |
| 40 | 10 | 0.912 | 97/108 | 8/11 | 0.737 | 3,300 | 1038 ms |
| 40 | 12 | 0.926 | 99/108 | 9/11 | 0.736 | 4,004 | 1038 ms |
