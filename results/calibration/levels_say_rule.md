## AI say rule per learning-curve rung (air TEST, 0.95 x 3)

Each rung of `results/training/learning_curve.md` replayed point by point through the real `airdraw.game.rounds.Game` by `scripts/eval/eval_say_rule.py --model models/<rung>.pt`. Backend per row: the ladder rungs run on torch (they have no .onnx), the live files (cnn_28_aug = the documented `say_rule.csv`, cnn_28_normal / cnn_28_easy = copies of their rung) on ONNX fp32 as live; each '(copy)' row must equal its source rung, which doubles as a torch-vs-ONNX check of the whole replay. Rule: top-1 at p >= 0.95 for 3 consecutive classifications, any label, each once, the target ends the round. Cadence: one classification per new raw point (play.py classifies when the drawing changed, ~1 per camera frame while the pen is down); pen-up pauses add none; pen-down backfill / pen-up tail drop not modelled. Frozen air TEST set data/air, report only (the levels were chosen on QD validation). Wilson 95% CIs; medians over the drawings where the target was said. FINISHED drawings, no human racing: upper bounds on AI wins and wrong words heard.

| level | N / class | backend | QD val top-1 | says target [95% CI] | time to target s, median | frac drawn at target, median | wrong words / drawing | >= 1 wrong [95% CI] | wrong before target | says nothing [95% CI] | top wrong pairs |
|---|---|---|---|---|---|---|---|---|---|---|---|
|  | 5 | torch | 13.2% | 0.0% [0.0%, 4.1%] | - | - | 0.00 | 0.0% [0.0%, 4.1%] | 0.0% | 100.0% [95.9%, 100.0%] | - |
|  | 10 | torch | 11.8% | 0.0% [0.0%, 4.1%] | - | - | 0.00 | 0.0% [0.0%, 4.1%] | 0.0% | 100.0% [95.9%, 100.0%] | - |
|  | 20 | torch | 43.0% | 0.0% [0.0%, 4.1%] | - | - | 0.00 | 0.0% [0.0%, 4.1%] | 0.0% | 100.0% [95.9%, 100.0%] | - |
|  | 25 | torch | 47.1% | 0.0% [0.0%, 4.1%] | - | - | 0.00 | 0.0% [0.0%, 4.1%] | 0.0% | 100.0% [95.9%, 100.0%] | - |
|  | 26 | torch | 50.9% | 0.0% [0.0%, 4.1%] | - | - | 0.00 | 0.0% [0.0%, 4.1%] | 0.0% | 100.0% [95.9%, 100.0%] | - |
|  | 28 | torch | 61.1% | 1.1% [0.2%, 6.0%] | 5.4 | 92.0% | 0.00 | 0.0% [0.0%, 4.1%] | 0.0% | 98.9% [94.0%, 99.8%] | - |
|  | 30 | torch | 65.2% | 2.2% [0.6%, 7.7%] | 6.5 | 72.4% | 0.00 | 0.0% [0.0%, 4.1%] | 0.0% | 97.8% [92.3%, 99.4%] | - |
|  | 40 | torch | 70.5% | 17.8% [11.2%, 26.9%] | 6.8 | 80.2% | 0.01 | 1.1% [0.2%, 6.0%] | 0.0% | 81.1% [71.8%, 87.9%] | bird->moon x1 |
|  | 50 | torch | 73.3% | 26.7% [18.6%, 36.6%] | 6.2 | 76.0% | 0.03 | 3.3% [1.1%, 9.3%] | 1.1% | 71.1% [61.0%, 79.5%] | bird->moon x1; crown->hat x1; house->pear x1 |
|  | 70 | torch | 77.3% | 36.7% [27.4%, 47.0%] | 7.6 | 77.3% | 0.06 | 5.6% [2.4%, 12.4%] | 2.2% | 60.0% [49.7%, 69.5%] | cloud->moustache x1; eyeglasses->moon x1; house->pear x1; lightning->moustache x1; sun->apple x1 |
| **easy** | 100 | torch | 80.7% | 43.3% [33.6%, 53.6%] | 7.1 | 73.4% | 0.09 | 8.9% [4.6%, 16.6%] | 3.3% | 51.1% [41.0%, 61.2%] | bird->moon x2; cat->apple x1; cloud->moustache x1; house->pear x1; lightning->moustache x1 |
| **normal** | 300 | torch | 86.2% | 67.8% [57.6%, 76.5%] | 6.7 | 70.9% | 0.18 | 17.8% [11.2%, 26.9%] | 11.1% | 25.6% [17.7%, 35.4%] | bird->moon x2; snowman->moon x2; sun->moon x2; apple->moon x1; cloud->moustache x1 |
|  | 1000 | torch | 90.3% | 74.4% [64.6%, 82.3%] | 6.0 | 61.9% | 0.20 | 18.9% [12.1%, 28.2%] | 14.4% | 21.1% [14.0%, 30.6%] | sun->apple x2; car->eyeglasses x1; car->cloud x1; cat->moon x1; cloud->moustache x1 |
| **hard** | 6000 | onnx | 93.0% | 82.2% [73.1%, 88.8%] | 6.1 | 63.4% | 0.27 | 26.7% [18.6%, 36.6%] | 24.4% | 15.6% [9.5%, 24.4%] | cloud->moustache x2; fish->moustache x2; sun->apple x2; apple->moon x1; car->eyeglasses x1 |
| **normal (copy)** | 300 | onnx | 86.2% | 67.8% [57.6%, 76.5%] | 6.7 | 70.9% | 0.18 | 17.8% [11.2%, 26.9%] | 11.1% | 25.6% [17.7%, 35.4%] | bird->moon x2; snowman->moon x2; sun->moon x2; apple->moon x1; cloud->moustache x1 |
| **easy (copy)** | 100 | onnx | 80.7% | 43.3% [33.6%, 53.6%] | 7.1 | 73.4% | 0.09 | 8.9% [4.6%, 16.6%] | 3.3% | 51.1% [41.0%, 61.2%] | bird->moon x2; cat->apple x1; cloud->moustache x1; house->pear x1; lightning->moustache x1 |
