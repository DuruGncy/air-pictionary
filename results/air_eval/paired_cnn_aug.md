# Day 4 paired comparison: cnn_28 (baseline) vs cnn_28_aug, filter none

## Air TEST (data/air, n=90)

| | aug correct | aug wrong |
|---|---|---|
| baseline correct | 83 | 0 |
| baseline wrong | 3 | 4 |

Top-1: baseline 83/90, aug 86/90. Discordant: baseline-only 0, aug-only 3. Exact McNemar two-sided p = 0.2500.
Mean p(true): baseline 0.902, aug 0.908; paired difference (aug - baseline) +0.006, bootstrap 95% CI [-0.008, +0.021] (10k resamples, seed 0).

| drawing | word | baseline top1 (p) | baseline p(true) | aug top1 (p) | aug p(true) | who is right |
|---|---|---|---|---|---|---|
| duck.ndjson#0 | duck | bird (0.81) | 0.16 | duck (0.55) | 0.55 | aug |
| eye.ndjson#2 | eye | moon (0.60) | 0.24 | eye (0.41) | 0.41 | aug |
| mug.ndjson#1 | mug | cup (0.48) | 0.40 | mug (0.47) | 0.47 | aug |

## Air DEV (data/air_rounds, n=16, truncated)

| | aug correct | aug wrong |
|---|---|---|
| baseline correct | 11 | 2 |
| baseline wrong | 0 | 3 |

Top-1: baseline 13/16, aug 11/16. Discordant: baseline-only 2, aug-only 0. Exact McNemar two-sided p = 0.5000.
Mean p(true): baseline 0.632, aug 0.587; paired difference (aug - baseline) -0.046, bootstrap 95% CI [-0.115, +0.028] (10k resamples, seed 0).

| drawing | word | baseline top1 (p) | baseline p(true) | aug top1 (p) | aug p(true) | who is right |
|---|---|---|---|---|---|---|
| bird.ndjson | bird | bird (0.53) | 0.53 | star (0.43) | 0.29 | baseline |
| tree.ndjson | tree | tree (0.52) | 0.52 | lightning (0.45) | 0.28 | baseline |

# Error analysis, air TEST, filter none

## cnn_28: 7 errors, 3 inside the five confusable pairs

| true -> predicted | count | confusable pair |
|---|---|---|
| duck -> bird | 2 | yes |
| car -> cloud | 1 | no |
| cup -> ladder | 1 | no |
| eye -> moon | 1 | no |
| mug -> cup | 1 | yes |
| mug -> fish | 1 | no |

Errors on true class in a confusable pair: 6/7 (those 10 classes are 30/90 of the test set).

| class | air top-1 (n=3) | QD test top-1 |
|---|---|---|
| apple | 3/3 | 94.9% |
| bird | 3/3 | 72.2% |
| car | 2/3 | 89.7% |
| cat | 3/3 | 90.2% |
| cloud | 3/3 | 94.7% |
| crown | 3/3 | 98.1% |
| cup | 2/3 | 72.4% |
| dog | 3/3 | 84.3% |
| duck | 1/3 | 82.7% |
| envelope | 3/3 | 99.5% |
| eye | 2/3 | 96.0% |
| eyeglasses | 3/3 | 96.2% |
| fish | 3/3 | 94.2% |
| hat | 3/3 | 95.6% |
| house | 3/3 | 98.4% |
| ice cream | 3/3 | 98.3% |
| key | 3/3 | 92.9% |
| ladder | 3/3 | 98.8% |
| lightning | 3/3 | 96.7% |
| moon | 3/3 | 94.4% |
| moustache | 3/3 | 95.6% |
| mug | 1/3 | 79.1% |
| pear | 3/3 | 93.6% |
| smiley face | 3/3 | 97.4% |
| snowman | 3/3 | 98.2% |
| star | 3/3 | 97.4% |
| sun | 3/3 | 97.7% |
| tree | 3/3 | 96.7% |
| umbrella | 3/3 | 97.3% |
| van | 3/3 | 90.4% |

## cnn_28_aug: 4 errors, 1 inside the five confusable pairs

| true -> predicted | count | confusable pair |
|---|---|---|
| car -> ice cream | 1 | no |
| cup -> ladder | 1 | no |
| duck -> bird | 1 | yes |
| mug -> bird | 1 | no |

Errors on true class in a confusable pair: 4/4 (those 10 classes are 30/90 of the test set).

| class | air top-1 (n=3) | QD test top-1 |
|---|---|---|
| apple | 3/3 | 96.0% |
| bird | 3/3 | 70.6% |
| car | 2/3 | 90.8% |
| cat | 3/3 | 89.5% |
| cloud | 3/3 | 94.2% |
| crown | 3/3 | 98.8% |
| cup | 2/3 | 69.0% |
| dog | 3/3 | 84.8% |
| duck | 2/3 | 84.0% |
| envelope | 3/3 | 99.1% |
| eye | 3/3 | 96.7% |
| eyeglasses | 3/3 | 96.4% |
| fish | 3/3 | 95.1% |
| hat | 3/3 | 95.9% |
| house | 3/3 | 98.7% |
| ice cream | 3/3 | 98.6% |
| key | 3/3 | 94.2% |
| ladder | 3/3 | 99.0% |
| lightning | 3/3 | 95.8% |
| moon | 3/3 | 94.4% |
| moustache | 3/3 | 95.0% |
| mug | 2/3 | 80.4% |
| pear | 3/3 | 93.6% |
| smiley face | 3/3 | 97.5% |
| snowman | 3/3 | 98.1% |
| star | 3/3 | 98.0% |
| sun | 3/3 | 98.1% |
| tree | 3/3 | 97.7% |
| umbrella | 3/3 | 97.9% |
| van | 3/3 | 91.9% |
