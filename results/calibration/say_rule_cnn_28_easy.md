## AI 'says a word' rule: point-by-point replay of finished drawings

Model `cnn_28_easy`, backend `onnx` (live default), driven through the real `airdraw.game.rounds.Game` (any label is said once top-1 at p >= t for L consecutive classifications, each label once, the target ends the round). Cadence: one classification per new raw point (play.py classifies when the drawing changed, ~1 per camera frame while the pen is down); pen-up pauses add none; pen-down backfill / pen-up tail drop not modelled. Air = frozen TEST set data/air (n = 90, report only); QD = Quick, Draw! test split, 50/class, seed 0 (n = 1500; simplified strokes: no time, much sparser points than raw air, so one classification = more ink). Wilson 95% CIs. Fraction = points drawn when the target is said / all points; time = seconds since the first point (pen-up pauses included). IQR in brackets (q1-q3) over the drawings where the target was said.

**Headline: air TEST, L = 3 (live default), new rule vs the old rule**

| rule | t | says target [95% CI] | frac drawn median (IQR) | time s median (IQR) | wrong words mean | >= 1 wrong [95% CI] | wrong before target | says nothing |
|---|---|---|---|---|---|---|---|---|
| new | 0.5 | 83.3% [74.3%, 89.6%] | 60% (35%-77%) | 5.4 (3.5-10.2) | 2.57 | 93.3% [86.2%, 96.9%] | 76.7% | 0.0% |
| new | 0.7 | 70.0% [59.9%, 78.5%] | 62% (38%-78%) | 5.3 (3.5-9.8) | 1.41 | 82.2% [73.1%, 88.8%] | 55.6% | 3.3% |
| new | 0.9 | 58.9% [48.6%, 68.5%] | 74% (52%-83%) | 7.5 (4.3-9.8) | 0.38 | 32.2% [23.5%, 42.4%] | 16.7% | 25.6% |
| new | 0.95 | 43.3% [33.6%, 53.6%] | 73% (51%-84%) | 7.1 (4.2-10.0) | 0.09 | 8.9% [4.6%, 16.6%] | 3.3% | 51.1% |
| new | 0.99 | 24.4% [16.7%, 34.2%] | 78% (60%-82%) | 8.6 (5.2-11.3) | 0.00 | 0.0% [0.0%, 4.1%] | 0.0% | 75.6% |
| old (target only) | 0.5 | 83.3% [74.3%, 89.6%] | 60% (35%-77%) | 5.4 (3.5-10.2) | (never says wrong words) | - | - | 16.7% |

**Air TEST, full grid**

| rule | t | L | says target [95% CI] | by 50% drawn | frac drawn at target, median (IQR) | time s, median (IQR) | wrong words mean / median / max | >= 1 wrong [95% CI] | wrong before target | says nothing | top wrong pairs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| new (say any) | 0.5 | 1 | 83.3% [74.3%, 89.6%] | 36.7% | 56% (34%-74%) | 5.2 (3.3-9.8) | 3.61 / 4 / 8 | 96.7% [90.7%, 98.9%] | 80.0% | 0.0% | apple->moon x3; bird->moustache x3; bird->moon x3; car->lightning x3; cloud->lightning x3 |
| new (say any) | 0.7 | 1 | 71.1% [61.0%, 79.5%] | 26.7% | 60% (37%-76%) | 5.5 (3.4-9.7) | 2.17 / 2 / 5 | 92.2% [84.8%, 96.2%] | 63.3% | 0.0% | apple->moon x3; bird->moustache x3; cloud->moustache x3; crown->moustache x3; crown->hat x3 |
| new (say any) | 0.9 | 1 | 60.0% [49.7%, 69.5%] | 13.3% | 73% (52%-81%) | 7.1 (3.9-9.6) | 0.67 / 1 / 3 | 52.2% [42.0%, 62.2%] | 31.1% | 18.9% | cloud->moustache x3; snowman->moon x3; bird->moustache x2; bird->moon x2; eyeglasses->moon x2 |
| new (say any) | 0.95 | 1 | 45.6% [35.7%, 55.8%] | 11.1% | 73% (52%-82%) | 7.0 (3.9-9.5) | 0.29 / 0 / 2 | 25.6% [17.7%, 35.4%] | 7.8% | 36.7% | bird->moon x2; snowman->apple x2; sun->apple x2; apple->moon x1; bird->moustache x1 |
| new (say any) | 0.99 | 1 | 26.7% [18.6%, 36.6%] | 5.6% | 77% (59%-83%) | 8.2 (4.4-10.7) | 0.01 / 0 / 1 | 1.1% [0.2%, 6.0%] | 1.1% | 73.3% | ladder->lightning x1 |
| new (say any) | 0.5 | 3 | 83.3% [74.3%, 89.6%] | 34.4% | 60% (35%-77%) | 5.4 (3.5-10.2) | 2.57 / 3 / 5 | 93.3% [86.2%, 96.9%] | 76.7% | 0.0% | apple->moon x3; bird->moustache x3; bird->moon x3; cloud->lightning x3; cloud->moustache x3 |
| new (say any) | 0.7 | 3 | 70.0% [59.9%, 78.5%] | 24.4% | 62% (38%-78%) | 5.3 (3.5-9.8) | 1.41 / 1 / 4 | 82.2% [73.1%, 88.8%] | 55.6% | 3.3% | apple->moon x3; cloud->moustache x3; crown->hat x3; duck->moustache x3; fish->moustache x3 |
| new (say any) | 0.9 | 3 | 58.9% [48.6%, 68.5%] | 11.1% | 74% (52%-83%) | 7.5 (4.3-9.8) | 0.38 / 0 / 2 | 32.2% [23.5%, 42.4%] | 16.7% | 25.6% | cloud->moustache x3; snowman->moon x3; bird->moustache x2; bird->moon x2; sun->apple x2 |
| new (say any) | 0.95 | 3 | 43.3% [33.6%, 53.6%] | 11.1% | 73% (51%-84%) | 7.1 (4.2-10.0) | 0.09 / 0 / 1 | 8.9% [4.6%, 16.6%] | 3.3% | 51.1% | bird->moon x2; cat->apple x1; cloud->moustache x1; house->pear x1; lightning->moustache x1 |
| new (say any) | 0.99 | 3 | 24.4% [16.7%, 34.2%] | 4.4% | 78% (60%-82%) | 8.6 (5.2-11.3) | 0.00 / 0 / 0 | 0.0% [0.0%, 4.1%] | 0.0% | 75.6% | - |
| new (say any) | 0.5 | 5 | 83.3% [74.3%, 89.6%] | 31.1% | 62% (37%-78%) | 5.5 (3.6-10.3) | 2.01 / 2 / 4 | 92.2% [84.8%, 96.2%] | 75.6% | 0.0% | apple->moon x3; bird->moon x3; cloud->moustache x3; crown->hat x3; cup->key x3 |
| new (say any) | 0.7 | 5 | 68.9% [58.7%, 77.5%] | 20.0% | 65% (42%-80%) | 5.4 (4.1-10.0) | 1.08 / 1 / 3 | 71.1% [61.0%, 79.5%] | 45.6% | 5.6% | cloud->moustache x3; crown->hat x3; duck->moustache x3; fish->moustache x3; snowman->moon x3 |
| new (say any) | 0.9 | 5 | 58.9% [48.6%, 68.5%] | 11.1% | 75% (53%-85%) | 7.6 (4.4-10.2) | 0.24 / 0 / 2 | 22.2% [14.9%, 31.8%] | 10.0% | 28.9% | snowman->moon x3; bird->moon x2; cloud->moustache x2; sun->apple x2; apple->moon x1 |
| new (say any) | 0.95 | 5 | 41.1% [31.5%, 51.4%] | 10.0% | 74% (51%-86%) | 7.2 (4.1-10.5) | 0.04 / 0 / 1 | 4.4% [1.7%, 10.9%] | 1.1% | 55.6% | bird->moon x1; cat->apple x1; house->pear x1; sun->apple x1 |
| new (say any) | 0.99 | 5 | 23.3% [15.8%, 33.1%] | 4.4% | 78% (62%-84%) | 8.1 (5.8-10.8) | 0.00 / 0 / 0 | 0.0% [0.0%, 4.1%] | 0.0% | 76.7% | - |
| **old (target only)** | 0.5 | 3 | 83.3% [74.3%, 89.6%] | 34.4% | 60% (35%-77%) | 5.4 (3.5-10.2) | 0.00 / 0 / 0 | 0.0% [0.0%, 4.1%] | 0.0% | 16.7% | - |

**Quick, Draw! test reference, full grid (fraction axis only)**

| rule | t | L | says target [95% CI] | by 50% drawn | frac drawn at target, median (IQR) | time s, median (IQR) | wrong words mean / median / max | >= 1 wrong [95% CI] | wrong before target | says nothing | top wrong pairs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| new (say any) | 0.5 | 1 | 85.7% [83.8%, 87.3%] | 31.0% | 61% (41%-76%) | - | 2.40 / 2 / 10 | 94.0% [92.7%, 95.1%] | 79.7% | 0.0% | sun->moon x48; snowman->moon x47; apple->moon x47; ladder->key x43; smiley face->moon x40 |
| new (say any) | 0.7 | 1 | 75.7% [73.5%, 77.8%] | 21.9% | 65% (48%-80%) | - | 1.18 / 1 / 6 | 72.3% [70.0%, 74.5%] | 51.6% | 3.5% | sun->moon x45; snowman->moon x45; apple->moon x42; mug->cup x33; smiley face->moon x32 |
| new (say any) | 0.9 | 1 | 56.3% [53.8%, 58.8%] | 11.3% | 72% (56%-84%) | - | 0.38 / 0 / 3 | 33.0% [30.7%, 35.4%] | 16.4% | 27.1% | snowman->moon x34; apple->moon x33; sun->moon x31; smiley face->moon x24; cat->moon x23 |
| new (say any) | 0.95 | 1 | 45.7% [43.2%, 48.2%] | 7.3% | 75% (59%-86%) | - | 0.18 / 0 / 2 | 16.9% [15.1%, 18.8%] | 7.5% | 45.0% | snowman->moon x27; apple->moon x18; cat->moon x17; sun->moon x16; smiley face->moon x13 |
| new (say any) | 0.99 | 1 | 23.2% [21.1%, 25.4%] | 1.9% | 79% (65%-90%) | - | 0.01 / 0 / 1 | 1.5% [1.0%, 2.2%] | 0.2% | 75.5% | car->hat x5; house->pear x3; star->pear x3; cloud->moustache x3; key->pear x2 |
| new (say any) | 0.5 | 3 | 79.9% [77.8%, 81.8%] | 19.9% | 68% (51%-82%) | - | 1.20 / 1 / 5 | 75.1% [72.8%, 77.2%] | 57.0% | 2.1% | sun->moon x47; snowman->moon x44; apple->moon x42; smiley face->moon x37; mug->cup x35 |
| new (say any) | 0.7 | 3 | 68.4% [66.0%, 70.7%] | 13.5% | 72% (56%-85%) | - | 0.59 / 0 / 3 | 47.5% [44.9%, 50.0%] | 28.4% | 12.5% | sun->moon x41; apple->moon x39; snowman->moon x38; smiley face->moon x30; cat->moon x30 |
| new (say any) | 0.9 | 3 | 48.2% [45.7%, 50.7%] | 6.0% | 78% (63%-88%) | - | 0.21 / 0 / 2 | 19.1% [17.2%, 21.2%] | 8.1% | 40.8% | apple->moon x24; snowman->moon x23; sun->moon x20; cat->moon x17; smiley face->moon x15 |
| new (say any) | 0.95 | 3 | 37.6% [35.2%, 40.1%] | 3.2% | 80% (65%-90%) | - | 0.08 / 0 / 2 | 7.3% [6.1%, 8.7%] | 2.3% | 57.5% | apple->moon x12; smiley face->moon x10; cat->apple x8; car->hat x8; cat->moon x7 |
| new (say any) | 0.99 | 3 | 17.5% [15.6%, 19.5%] | 0.7% | 85% (71%-94%) | - | 0.01 / 0 / 1 | 0.7% [0.4%, 1.2%] | 0.0% | 81.9% | car->hat x5; house->pear x2; cloud->moustache x1; snowman->umbrella x1; snowman->hat x1 |
| new (say any) | 0.5 | 5 | 72.5% [70.2%, 74.7%] | 12.3% | 73% (57%-86%) | - | 0.70 / 1 / 4 | 53.7% [51.2%, 56.2%] | 34.3% | 8.1% | snowman->moon x42; sun->moon x41; apple->moon x40; cat->moon x32; smiley face->moon x30 |
| new (say any) | 0.7 | 5 | 60.8% [58.3%, 63.2%] | 7.9% | 78% (62%-89%) | - | 0.38 / 0 / 3 | 33.4% [31.1%, 35.8%] | 16.6% | 22.4% | snowman->moon x33; sun->moon x32; apple->moon x31; smiley face->moon x28; cat->moon x27 |
| new (say any) | 0.9 | 5 | 39.7% [37.3%, 42.2%] | 3.0% | 81% (68%-92%) | - | 0.10 / 0 / 2 | 9.1% [7.7%, 10.6%] | 3.4% | 54.6% | apple->moon x12; smiley face->moon x11; cat->apple x11; snowman->moon x10; sun->moon x9 |
| new (say any) | 0.95 | 5 | 29.8% [27.5%, 32.2%] | 1.1% | 84% (72%-93%) | - | 0.04 / 0 / 1 | 3.5% [2.7%, 4.6%] | 1.0% | 67.7% | smiley face->moon x7; apple->moon x5; car->hat x5; sun->moon x4; house->pear x4 |
| new (say any) | 0.99 | 5 | 11.9% [10.4%, 13.7%] | 0.2% | 86% (73%-95%) | - | 0.00 / 0 / 1 | 0.2% [0.1%, 0.6%] | 0.0% | 87.9% | car->hat x3 |
| **old (target only)** | 0.5 | 3 | 79.9% [77.8%, 81.8%] | 19.9% | 68% (51%-82%) | - | 0.00 / 0 / 0 | 0.0% [0.0%, 0.3%] | 0.0% | 20.1% | - |

**Sanity check (L = 1, last point vs single-shot calibration view):** single-shot = the finished drawing classified once, top-1 == target with p >= t (= coverage x selective accuracy in `calibration.md`). The replay must say the target in at least those drawings (it may say it earlier, or say it at a prefix even if the finished drawing is wrong).

| set | t | single-shot coverage | selective acc | single-shot correct & confident | replay L=1 says target | final correct & confident but NOT said (must be 0) |
|---|---|---|---|---|---|---|
| air | 0.5 | 77/90 = 85.6% | 85.7% | 66/90 | 75/90 | 0 |
| air | 0.7 | 59/90 = 65.6% | 88.1% | 52/90 | 64/90 | 0 |
| air | 0.9 | 37/90 = 41.1% | 100.0% | 37/90 | 54/90 | 0 |
| air | 0.95 | 29/90 = 32.2% | 100.0% | 29/90 | 41/90 | 0 |
| air | 0.99 | 12/90 = 13.3% | 100.0% | 12/90 | 24/90 | 0 |
| qd | 0.5 | 1231/1500 = 82.1% | 89.7% | 1104/1500 | 1285/1500 | 0 |
| qd | 0.7 | 1005/1500 = 67.0% | 94.5% | 950/1500 | 1136/1500 | 0 |
| qd | 0.9 | 689/1500 = 45.9% | 99.1% | 683/1500 | 845/1500 | 0 |
| qd | 0.95 | 529/1500 = 35.3% | 99.6% | 527/1500 | 685/1500 | 0 |
| qd | 0.99 | 263/1500 = 17.5% | 100.0% | 263/1500 | 348/1500 | 0 |

Replay probabilities vs a fresh `classify()` in the main process: max |dp| = 0.0e+00. Sanity PASS.

**Plain-language reading (air TEST, L = 3):**

1. Old rule (target only, 0.5 x 3): the AI would have locked on 83.3% of the drawings, at a median 59.7% of the points (5.4 s).
2. New rule at 0.95 x 3: it says the target on 43.3% [33.6%, 53.6%], at a median 73.4% of the points (7.1 s) vs 83.3% at 59.7% (5.4 s) for the old lock; it never says the target on 51/90 drawings.
3. On the way it blurts 0.09 wrong words per drawing on average; 8.9% of drawings get at least one, 3.3% get a wrong word before the right one, and it says nothing at all on 51.1%.
4. The same say-anything rule at 0.5 x 3 would say the target on 83.3% but blurt 2.57 wrong words per drawing (93.3% with >= 1): the threshold trades early, frequent wins for fewer false shouts.
5. These are finished drawings replayed without a human racing: live rounds end earlier when the friend guesses, so these rates are an upper bound on AI wins and on wrong words heard.

**Caveats:** (a) a replay of FINISHED drawings has no human racing and the drawer cannot react to the AI's wrong words (live, a drawer may add detail after a wrong shout); (b) live rounds end earlier when the human guesses, so the AI's win rate and wrong-word counts here are upper bounds for a given drawing; (c) the cadence is one classification per raw point (see above), the pen-down backfill (up to 3 points per classification) means live streaks can need slightly more ink than here; (d) the air test drawings were drawn without live feedback for this rule, and `data/air_rounds/` (biased: the player adapted to the live guesses) is deliberately not mixed in; (e) QD points are simplified and sparse, so QD fractions are not comparable 1:1 with air; (f) n = 90 air drawings: read the CIs.

Runtime: 75s total (classification air 29s, qd 14s on 12 worker processes, 1 thread each; rules 14s).
