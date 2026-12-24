# Evidence that reaches the model

Written by `eval/run_context_eval.py` on `heldout.jsonl`: 18 answerable questions, index `window-400-header`, corpora `corpora-v1`. When this ran, the app re-ranked 20 and gave the model 6. Times are for the whole search on a laptop.

| Re-ranked | Passages | Context recall | All evidence | Same, several facts | Context precision | Passage tokens (about) | Median time |
|---|---|---|---|---|---|---|---|
| 20 | 4 | 0.778 | 14/18 | 1/1 | 0.662 | 1,022 | 542 ms |
| 20 | 6 | 0.833 | 15/18 | 1/1 | 0.650 | 1,542 | 542 ms |
| 20 | 8 | 0.833 | 15/18 | 1/1 | 0.643 | 2,099 | 542 ms |
| 20 | 10 | 0.833 | 15/18 | 1/1 | 0.638 | 2,678 | 542 ms |
| 20 | 12 | 0.833 | 15/18 | 1/1 | 0.634 | 3,321 | 542 ms |
