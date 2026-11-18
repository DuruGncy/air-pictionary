## The 50-word model on the air TEST set: old vs new words

Model `cnn_28_aug_c50` (50 words). Frozen air TEST set `data/air` (report only, never trained or tuned on): 150 drawings, 3 per word; 90 of the 30 old words, 60 of the 20 new words (recorded 42 on 2026-11-09, 18 on 2026-11-15). Top-1 = filter `none` (live path) from `eval_cnn_28_aug_c50.csv`. Say rule = the live rule (any label top-1 at p >= 0.95 for 3 consecutive classifications), replayed point by point on FINISHED drawings (`say_rule_per_drawing_c50.csv`; no human racing, so upper bounds). Wilson 95% CIs; medians over the drawings where the target was said.

| model | words | n | air top-1 k/n | air top-1 [95% CI] | says target [95% CI] | median % drawn when said | median s when said | wrong words / drawing | says nothing [95% CI] |
|---|---|---|---|---|---|---|---|---|---|
| cnn_28_aug_c50 | 30 old words | 90 | 81/90 | 90.0% [82.1, 94.6] | 77.8% [68.2, 85.1] | 66.0% | 6.5 | 0.26 | 20.0% [13.0, 29.4] |
| cnn_28_aug_c50 | 20 new words | 60 | 59/60 | 98.3% [91.1, 99.7] | 73.3% [61.0, 82.9] | 85.0% | 8.1 | 0.28 | 20.0% [11.8, 31.8] |
| cnn_28_aug_c50 | all 50 words | 150 | 140/150 | 93.3% [88.2, 96.3] | 76.0% [68.6, 82.1] | 73.5% | 7.2 | 0.27 | 20.0% [14.4, 27.1] |
| cnn_28_aug (reference) | 30 old words | 90 | 86/90 | 95.6% [89.1, 98.3] | 82.2% [73.1, 88.8] | 63.4% | 6.1 | 0.27 | 15.6% [9.5, 24.4] |

Says-target k/n: 30 old words 70/90; 20 new words 44/60; all 50 words 114/150; cnn_28_aug 74/90. Says-nothing k/n: 30 old words 18/90; 20 new words 12/60; all 50 words 30/150; cnn_28_aug 14/90.

**New words by recording date** (cnn_28_aug_c50):

| recorded | n | air top-1 [95% CI] | says target [95% CI] | wrong words / drawing |
|---|---|---|---|---|
| 2026-11-09 | 42 | 41/42 = 97.6% [87.7, 99.6] | 30/42 = 71.4% [56.4, 82.8] | 0.14 |
| 2026-11-15 | 18 | 18/18 = 100.0% [82.4, 100.0] | 14/18 = 77.8% [54.8, 91.0] | 0.61 |

**Paired, the 90 old-word drawings: cnn_28_aug (30 words) vs cnn_28_aug_c50 (50 words), top-1, filter none**

| | c50 correct | c50 wrong |
|---|---|---|
| 30-word correct | 81 | 5 |
| 30-word wrong | 0 | 4 |

Discordant: 5 correct only with the 30-word model, 0 only with the 50-word model; exact McNemar p = 0.0625. Mean p(true) difference (c50 minus 30-word) -0.033, paired bootstrap 95% CI [-0.060, -0.009] (10k resamples, seed 0).

Discordant drawings: car.ndjson#2 (car): 30-word car 0.63, c50 van 0.70; cup.ndjson#0 (cup): 30-word cup 0.90, c50 candle 0.63; eye.ndjson#2 (eye): 30-word eye 0.41, c50 donut 1.00; mug.ndjson#1 (mug): 30-word mug 0.47, c50 cup 0.33; tree.ndjson#1 (tree): 30-word tree 0.79, c50 flower 0.61.

Paired says-target (0.95 x 3) on the same 90: 5 said only by the 30-word model, 1 only by the 50-word model; exact McNemar p = 0.219.

c50 errors on old words: car->flower x1; car->van x1; cup->candle x1; cup->beard x1; duck->bird x1; eye->donut x1; mug->cup x1; mug->bowtie x1; tree->flower x1.

Reproduction check: `cnn_28_aug` re-run on the current `data/air` (90 old-word drawings, torch, filter none) vs the stored `eval_cnn_28_aug.csv`: same files, max |p(true) diff| = 4.8e-06.

**Per new word (cnn_28_aug_c50, n = 3 each)**

| word | recorded | top-1 k/3 | wrong top-1 predictions | most common runner-up (top-2) | says target k/3 | wrong words said | which wrong words |
|---|---|---|---|---|---|---|---|
| airplane | 2026-11-09 | 3/3 | - | bird | 3/3 | 1 | eyeglasses x1 |
| banana | 2026-11-09 | 2/3 | moon x1 | lightning | 0/3 | 1 | ear x1 |
| beard | 2026-11-15 | 3/3 | - | hamburger | 0/3 | 3 | diamond x3 |
| bowtie | 2026-11-15 | 3/3 | - | fish | 3/3 | 0 | - |
| butterfly | 2026-11-09 | 3/3 | - | flower | 3/3 | 0 | - |
| candle | 2026-11-09 | 3/3 | - | spoon | 2/3 | 0 | - |
| clock | 2026-11-15 | 3/3 | - | compass | 3/3 | 3 | moon x2; ear x1 |
| compass | 2026-11-09 | 3/3 | - | clock | 1/3 | 1 | banana x1 |
| cookie | 2026-11-15 | 3/3 | - | moon | 3/3 | 2 | banana x2 |
| diamond | 2026-11-09 | 3/3 | - | ice cream | 3/3 | 0 | - |
| donut | 2026-11-09 | 3/3 | - | moon | 3/3 | 1 | moon x1 |
| ear | 2026-11-09 | 3/3 | - | bird | 1/3 | 0 | - |
| flower | 2026-11-09 | 3/3 | - | tree | 3/3 | 1 | fork x1 |
| fork | 2026-11-09 | 3/3 | - | flower | 3/3 | 0 | - |
| hamburger | 2026-11-15 | 3/3 | - | hat | 3/3 | 1 | house x1 |
| hand | 2026-11-09 | 3/3 | - | fork | 3/3 | 0 | - |
| pizza | 2026-11-15 | 3/3 | - | compass | 2/3 | 2 | moon x1; donut x1 |
| scissors | 2026-11-09 | 3/3 | - | butterfly | 2/3 | 0 | - |
| snail | 2026-11-09 | 3/3 | - | hat | 2/3 | 0 | - |
| spoon | 2026-11-09 | 3/3 | - | ear | 1/3 | 1 | ear x1 |

**Quick, Draw! test (same model), mean of per-class test accuracies** (`cnn_metrics_aug_c50.json` `per_class_test_acc`; each class has the same number of test images):

| words | n words | mean per-class top-1 | weakest | strongest |
|---|---|---|---|---|
| 30 old words | 30 | 91.2% | cup 68.0% | envelope 98.9% |
| 20 new words | 20 | 92.8% | compass 83.2% | candle 97.8% |
| all 50 words | 50 | 91.9% | | |
