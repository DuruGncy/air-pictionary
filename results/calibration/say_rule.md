## AI 'says a word' rule: point-by-point replay of finished drawings

Model `cnn_28_aug`, backend `onnx` (live default), driven through the real `airdraw.game.rounds.Game` (any label is said once top-1 at p >= t for L consecutive classifications, each label once, the target ends the round). Cadence: one classification per new raw point (play.py classifies when the drawing changed, ~1 per camera frame while the pen is down); pen-up pauses add none; pen-down backfill / pen-up tail drop not modelled. Air = frozen TEST set data/air (n = 90, report only); QD = Quick, Draw! test split, 50/class, seed 0 (n = 1500; simplified strokes: no time, much sparser points than raw air, so one classification = more ink). Wilson 95% CIs. Fraction = points drawn when the target is said / all points; time = seconds since the first point (pen-up pauses included). IQR in brackets (q1-q3) over the drawings where the target was said.

**Headline: air TEST, L = 3 (live default), new rule vs the old rule**

| rule | t | says target [95% CI] | frac drawn median (IQR) | time s median (IQR) | wrong words mean | >= 1 wrong [95% CI] | wrong before target | says nothing |
|---|---|---|---|---|---|---|---|---|
| new | 0.5 | 96.7% [90.7%, 98.9%] | 50% (35%-69%) | 4.8 (3.5-9.0) | 2.24 | 95.6% [89.1%, 98.3%] | 92.2% | 0.0% |
| new | 0.7 | 94.4% [87.6%, 97.6%] | 56% (41%-73%) | 5.8 (3.9-9.9) | 1.13 | 74.4% [64.6%, 82.3%] | 68.9% | 0.0% |
| new | 0.9 | 86.7% [78.1%, 92.2%] | 60% (45%-78%) | 5.8 (4.4-10.2) | 0.47 | 42.2% [32.5%, 52.5%] | 37.8% | 8.9% |
| new | 0.95 | 82.2% [73.1%, 88.8%] | 63% (49%-81%) | 6.1 (4.5-10.4) | 0.27 | 26.7% [18.6%, 36.6%] | 24.4% | 15.6% |
| new | 0.99 | 71.1% [61.0%, 79.5%] | 67% (52%-85%) | 6.7 (4.8-10.1) | 0.10 | 10.0% [5.4%, 17.9%] | 7.8% | 26.7% |
| old (target only) | 0.5 | 96.7% [90.7%, 98.9%] | 50% (35%-69%) | 4.8 (3.5-9.0) | (never says wrong words) | - | - | 3.3% |

**Air TEST, full grid**

| rule | t | L | says target [95% CI] | by 50% drawn | frac drawn at target, median (IQR) | time s, median (IQR) | wrong words mean / median / max | >= 1 wrong [95% CI] | wrong before target | says nothing | top wrong pairs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| new (say any) | 0.5 | 1 | 96.7% [90.7%, 98.9%] | 55.6% | 41% (26%-66%) | 4.3 (2.8-7.9) | 3.22 / 3 / 10 | 92.2% [84.8%, 96.2%] | 88.9% | 0.0% | apple->moon x3; car->moon x3; cat->moon x3; cloud->lightning x3; cloud->moustache x3 |
| new (say any) | 0.7 | 1 | 94.4% [87.6%, 97.6%] | 44.4% | 53% (37%-72%) | 5.3 (3.4-9.6) | 2.01 / 2 / 5 | 93.3% [86.2%, 96.9%] | 87.8% | 0.0% | apple->moon x3; cat->moon x3; cloud->lightning x3; cloud->moustache x3; duck->lightning x3 |
| new (say any) | 0.9 | 1 | 86.7% [78.1%, 92.2%] | 32.2% | 59% (43%-77%) | 5.6 (4.2-10.1) | 0.80 / 1 / 3 | 61.1% [50.8%, 70.5%] | 53.3% | 5.6% | cloud->moustache x3; fish->moustache x3; snowman->moon x3; sun->apple x3; apple->moon x2 |
| new (say any) | 0.95 | 1 | 82.2% [73.1%, 88.8%] | 27.8% | 62% (46%-79%) | 6.0 (4.4-10.2) | 0.42 / 0 / 2 | 38.9% [29.5%, 49.2%] | 34.4% | 13.3% | sun->apple x3; cloud->moustache x2; eyeglasses->moon x2; fish->moustache x2; star->lightning x2 |
| new (say any) | 0.99 | 1 | 71.1% [61.0%, 79.5%] | 18.9% | 64% (49%-82%) | 6.5 (4.6-9.3) | 0.14 / 0 / 1 | 14.4% [8.6%, 23.2%] | 12.2% | 26.7% | cloud->moustache x2; car->eyeglasses x1; car->cloud x1; dog->lightning x1; eyeglasses->lightning x1 |
| new (say any) | 0.5 | 3 | 96.7% [90.7%, 98.9%] | 48.9% | 50% (35%-69%) | 4.8 (3.5-9.0) | 2.24 / 2 / 8 | 95.6% [89.1%, 98.3%] | 92.2% | 0.0% | apple->moon x3; bird->moon x3; cat->moon x3; cloud->moustache x3; duck->lightning x3 |
| new (say any) | 0.7 | 3 | 94.4% [87.6%, 97.6%] | 41.1% | 56% (41%-73%) | 5.8 (3.9-9.9) | 1.13 / 1 / 3 | 74.4% [64.6%, 82.3%] | 68.9% | 0.0% | cloud->moustache x3; duck->lightning x3; fish->moustache x3; house->lightning x3; pear->lightning x3 |
| new (say any) | 0.9 | 3 | 86.7% [78.1%, 92.2%] | 30.0% | 60% (45%-78%) | 5.8 (4.4-10.2) | 0.47 / 0 / 2 | 42.2% [32.5%, 52.5%] | 37.8% | 8.9% | fish->moustache x3; sun->apple x3; cloud->moustache x2; eyeglasses->moon x2; snowman->moon x2 |
| new (say any) | 0.95 | 3 | 82.2% [73.1%, 88.8%] | 24.4% | 63% (49%-81%) | 6.1 (4.5-10.4) | 0.27 / 0 / 1 | 26.7% [18.6%, 36.6%] | 24.4% | 15.6% | cloud->moustache x2; fish->moustache x2; sun->apple x2; apple->moon x1; car->eyeglasses x1 |
| new (say any) | 0.99 | 3 | 71.1% [61.0%, 79.5%] | 17.8% | 67% (52%-85%) | 6.7 (4.8-10.1) | 0.10 / 0 / 1 | 10.0% [5.4%, 17.9%] | 7.8% | 26.7% | car->eyeglasses x1; car->cloud x1; cloud->moustache x1; fish->moustache x1; ice cream->eyeglasses x1 |
| new (say any) | 0.5 | 5 | 96.7% [90.7%, 98.9%] | 44.4% | 55% (37%-75%) | 5.4 (3.6-9.1) | 1.53 / 1 / 5 | 82.2% [73.1%, 88.8%] | 78.9% | 0.0% | apple->moon x3; cat->moon x3; cloud->moustache x3; duck->lightning x3; fish->moustache x3 |
| new (say any) | 0.7 | 5 | 93.3% [86.2%, 96.9%] | 36.7% | 57% (41%-75%) | 5.7 (3.9-9.9) | 0.92 / 1 / 3 | 65.6% [55.3%, 74.6%] | 58.9% | 0.0% | cloud->moustache x3; duck->lightning x3; fish->moustache x3; snowman->moon x3; sun->apple x3 |
| new (say any) | 0.9 | 5 | 86.7% [78.1%, 92.2%] | 27.8% | 63% (47%-81%) | 6.0 (4.5-10.3) | 0.40 / 0 / 2 | 37.8% [28.5%, 48.1%] | 33.3% | 8.9% | fish->moustache x3; sun->apple x3; cloud->moustache x2; eyeglasses->moon x2; snowman->moon x2 |
| new (say any) | 0.95 | 5 | 81.1% [71.8%, 87.9%] | 22.2% | 64% (50%-83%) | 6.2 (4.6-10.5) | 0.23 / 0 / 1 | 23.3% [15.8%, 33.1%] | 21.1% | 16.7% | cloud->moustache x2; fish->moustache x2; sun->apple x2; apple->moon x1; car->eyeglasses x1 |
| new (say any) | 0.99 | 5 | 67.8% [57.6%, 76.5%] | 14.4% | 67% (54%-86%) | 6.9 (5.0-10.5) | 0.07 / 0 / 1 | 6.7% [3.1%, 13.8%] | 3.3% | 28.9% | car->eyeglasses x1; car->cloud x1; ice cream->eyeglasses x1; star->lightning x1; sun->apple x1 |
| **old (target only)** | 0.5 | 3 | 96.7% [90.7%, 98.9%] | 48.9% | 50% (35%-69%) | 4.8 (3.5-9.0) | 0.00 / 0 / 0 | 0.0% [0.0%, 4.1%] | 0.0% | 3.3% | - |

**Quick, Draw! test reference, full grid (fraction axis only)**

| rule | t | L | says target [95% CI] | by 50% drawn | frac drawn at target, median (IQR) | time s, median (IQR) | wrong words mean / median / max | >= 1 wrong [95% CI] | wrong before target | says nothing | top wrong pairs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| new (say any) | 0.5 | 1 | 97.2% [96.2%, 97.9%] | 47.3% | 52% (35%-67%) | - | 1.77 / 2 / 7 | 82.7% [80.7%, 84.6%] | 80.1% | 0.1% | sun->moon x49; snowman->moon x49; mug->cup x47; smiley face->moon x41; apple->moon x41 |
| new (say any) | 0.7 | 1 | 94.6% [93.3%, 95.6%] | 38.3% | 57% (40%-71%) | - | 0.93 / 1 / 5 | 62.6% [60.1%, 65.0%] | 57.9% | 0.7% | snowman->moon x48; sun->moon x45; mug->cup x44; apple->moon x38; cat->moon x34 |
| new (say any) | 0.9 | 1 | 86.3% [84.4%, 87.9%] | 26.7% | 62% (47%-76%) | - | 0.41 / 0 / 4 | 34.9% [32.6%, 37.4%] | 27.7% | 6.5% | sun->moon x41; snowman->moon x35; smiley face->moon x26; cat->moon x26; apple->moon x24 |
| new (say any) | 0.95 | 1 | 81.7% [79.7%, 83.6%] | 20.3% | 65% (51%-78%) | - | 0.23 / 0 / 3 | 21.8% [19.8%, 24.0%] | 17.2% | 13.7% | snowman->moon x28; sun->moon x22; smiley face->moon x21; cat->moon x20; apple->moon x13 |
| new (say any) | 0.99 | 1 | 72.1% [69.8%, 74.3%] | 11.3% | 72% (58%-84%) | - | 0.05 / 0 / 2 | 4.8% [3.8%, 6.0%] | 3.2% | 26.3% | car->hat x6; cat->moon x5; tree->ladder x4; cloud->moustache x4; tree->cloud x3 |
| new (say any) | 0.5 | 3 | 95.1% [93.9%, 96.1%] | 31.9% | 60% (45%-74%) | - | 0.90 / 1 / 5 | 63.4% [60.9%, 65.8%] | 59.1% | 0.6% | snowman->moon x47; sun->moon x46; mug->cup x46; apple->moon x36; smiley face->moon x34 |
| new (say any) | 0.7 | 3 | 90.9% [89.3%, 92.2%] | 25.9% | 65% (49%-77%) | - | 0.53 / 0 / 5 | 43.3% [40.8%, 45.8%] | 37.2% | 3.1% | sun->moon x43; snowman->moon x39; mug->cup x36; cat->moon x31; apple->moon x31 |
| new (say any) | 0.9 | 3 | 81.7% [79.7%, 83.6%] | 15.5% | 69% (55%-82%) | - | 0.23 / 0 / 3 | 21.4% [19.4%, 23.5%] | 16.2% | 13.1% | snowman->moon x27; sun->moon x26; smiley face->moon x22; cat->moon x22; apple->moon x17 |
| new (say any) | 0.95 | 3 | 76.2% [74.0%, 78.3%] | 11.1% | 72% (58%-84%) | - | 0.12 / 0 / 2 | 11.6% [10.1%, 13.3%] | 8.5% | 20.7% | smiley face->moon x17; cat->moon x16; snowman->moon x13; sun->moon x10; car->hat x10 |
| new (say any) | 0.99 | 3 | 63.2% [60.7%, 65.6%] | 5.6% | 78% (65%-89%) | - | 0.02 / 0 / 1 | 2.2% [1.6%, 3.1%] | 1.1% | 35.7% | car->hat x5; cloud->moustache x4; tree->cloud x3; lightning->cloud x2; eye->moustache x2 |
| new (say any) | 0.5 | 5 | 91.9% [90.4%, 93.1%] | 21.7% | 67% (52%-81%) | - | 0.57 / 0 / 4 | 47.3% [44.8%, 49.9%] | 41.5% | 2.3% | sun->moon x43; snowman->moon x43; mug->cup x40; apple->moon x33; smiley face->moon x31 |
| new (say any) | 0.7 | 5 | 86.1% [84.3%, 87.8%] | 16.5% | 70% (55%-82%) | - | 0.34 / 0 / 3 | 30.7% [28.4%, 33.0%] | 24.2% | 7.4% | sun->moon x37; snowman->moon x33; mug->cup x30; cat->moon x28; smiley face->moon x26 |
| new (say any) | 0.9 | 5 | 75.4% [73.2%, 77.5%] | 9.6% | 74% (61%-86%) | - | 0.12 / 0 / 2 | 12.0% [10.5%, 13.7%] | 8.5% | 21.1% | smiley face->moon x20; snowman->moon x20; cat->moon x16; sun->moon x9; car->hat x9 |
| new (say any) | 0.95 | 5 | 67.7% [65.3%, 70.1%] | 6.3% | 77% (65%-88%) | - | 0.06 / 0 / 1 | 5.9% [4.8%, 7.2%] | 3.9% | 30.3% | cat->moon x8; car->hat x8; smiley face->moon x6; snowman->moon x6; sun->moon x4 |
| new (say any) | 0.99 | 5 | 53.3% [50.7%, 55.8%] | 3.2% | 81% (70%-91%) | - | 0.01 / 0 / 1 | 1.4% [0.9%, 2.1%] | 0.7% | 46.0% | cloud->moustache x4; tree->cloud x3; car->hat x3; star->lightning x1; cloud->hat x1 |
| **old (target only)** | 0.5 | 3 | 95.1% [93.9%, 96.1%] | 31.9% | 60% (45%-74%) | - | 0.00 / 0 / 0 | 0.0% [0.0%, 0.3%] | 0.0% | 4.9% | - |

**Sanity check (L = 1, last point vs single-shot calibration view):** single-shot = the finished drawing classified once, top-1 == target with p >= t (= coverage x selective accuracy in `calibration.md`). The replay must say the target in at least those drawings (it may say it earlier, or say it at a prefix even if the finished drawing is wrong).

| set | t | single-shot coverage | selective acc | single-shot correct & confident | replay L=1 says target | final correct & confident but NOT said (must be 0) |
|---|---|---|---|---|---|---|
| air | 0.5 | 86/90 = 95.6% | 97.7% | 84/90 | 87/90 | 0 |
| air | 0.7 | 81/90 = 90.0% | 100.0% | 81/90 | 85/90 | 0 |
| air | 0.9 | 72/90 = 80.0% | 100.0% | 72/90 | 78/90 | 0 |
| air | 0.95 | 66/90 = 73.3% | 100.0% | 66/90 | 74/90 | 0 |
| air | 0.99 | 58/90 = 64.4% | 100.0% | 58/90 | 64/90 | 0 |
| qd | 0.5 | 1455/1500 = 97.0% | 94.7% | 1378/1500 | 1458/1500 | 0 |
| qd | 0.7 | 1343/1500 = 89.5% | 97.4% | 1308/1500 | 1419/1500 | 0 |
| qd | 0.9 | 1192/1500 = 79.5% | 99.2% | 1182/1500 | 1294/1500 | 0 |
| qd | 0.95 | 1117/1500 = 74.5% | 99.9% | 1116/1500 | 1226/1500 | 0 |
| qd | 0.99 | 955/1500 = 63.7% | 100.0% | 955/1500 | 1082/1500 | 0 |

Replay probabilities vs a fresh `classify()` in the main process: max |dp| = 0.0e+00. Sanity PASS.

**Plain-language reading (air TEST, L = 3):**

1. Old rule (target only, 0.5 x 3): the AI would have locked on 96.7% of the drawings, at a median 49.7% of the points (4.8 s).
2. New rule at 0.95 x 3: it says the target on 82.2% [73.1%, 88.8%], at a median 63.4% of the points (6.1 s) vs 96.7% at 49.7% (4.8 s) for the old lock; it never says the target on 16/90 drawings.
3. On the way it blurts 0.27 wrong words per drawing on average; 26.7% of drawings get at least one, 24.4% get a wrong word before the right one, and it says nothing at all on 15.6%.
4. The same say-anything rule at 0.5 x 3 would say the target on 96.7% but blurt 2.24 wrong words per drawing (95.6% with >= 1): the threshold trades early, frequent wins for fewer false shouts.
5. These are finished drawings replayed without a human racing: live rounds end earlier when the friend guesses, so these rates are an upper bound on AI wins and on wrong words heard.

**Caveats:** (a) a replay of FINISHED drawings has no human racing and the drawer cannot react to the AI's wrong words (live, a drawer may add detail after a wrong shout); (b) live rounds end earlier when the human guesses, so the AI's win rate and wrong-word counts here are upper bounds for a given drawing; (c) the cadence is one classification per raw point (see above), the pen-down backfill (up to 3 points per classification) means live streaks can need slightly more ink than here; (d) the air test drawings were drawn without live feedback for this rule, and `data/air_rounds/` (biased: the player adapted to the live guesses) is deliberately not mixed in; (e) QD points are simplified and sparse, so QD fractions are not comparable 1:1 with air; (f) n = 90 air drawings: read the CIs.

Runtime: 77s total (classification air 32s, qd 15s on 12 worker processes, 1 thread each; rules 12s).
