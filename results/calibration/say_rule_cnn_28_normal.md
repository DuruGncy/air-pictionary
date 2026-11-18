## AI 'says a word' rule: point-by-point replay of finished drawings

Model `cnn_28_normal`, backend `onnx` (live default), driven through the real `airdraw.game.rounds.Game` (any label is said once top-1 at p >= t for L consecutive classifications, each label once, the target ends the round). Cadence: one classification per new raw point (play.py classifies when the drawing changed, ~1 per camera frame while the pen is down); pen-up pauses add none; pen-down backfill / pen-up tail drop not modelled. Air = frozen TEST set data/air (n = 90, report only); QD = Quick, Draw! test split, 50/class, seed 0 (n = 1500; simplified strokes: no time, much sparser points than raw air, so one classification = more ink). Wilson 95% CIs. Fraction = points drawn when the target is said / all points; time = seconds since the first point (pen-up pauses included). IQR in brackets (q1-q3) over the drawings where the target was said.

**Headline: air TEST, L = 3 (live default), new rule vs the old rule**

| rule | t | says target [95% CI] | frac drawn median (IQR) | time s median (IQR) | wrong words mean | >= 1 wrong [95% CI] | wrong before target | says nothing |
|---|---|---|---|---|---|---|---|---|
| new | 0.5 | 91.1% [83.4%, 95.4%] | 53% (36%-71%) | 5.4 (3.5-9.3) | 2.29 | 97.8% [92.3%, 99.4%] | 88.9% | 0.0% |
| new | 0.7 | 81.1% [71.8%, 87.9%] | 58% (40%-75%) | 5.6 (3.9-9.1) | 1.34 | 83.3% [74.3%, 89.6%] | 67.8% | 3.3% |
| new | 0.9 | 74.4% [64.6%, 82.3%] | 64% (44%-82%) | 6.1 (4.2-10.3) | 0.43 | 34.4% [25.4%, 44.7%] | 25.6% | 16.7% |
| new | 0.95 | 67.8% [57.6%, 76.5%] | 71% (51%-85%) | 6.7 (4.4-10.5) | 0.18 | 17.8% [11.2%, 26.9%] | 11.1% | 25.6% |
| new | 0.99 | 46.7% [36.7%, 56.9%] | 75% (59%-85%) | 7.4 (4.7-10.0) | 0.00 | 0.0% [0.0%, 4.1%] | 0.0% | 53.3% |
| old (target only) | 0.5 | 91.1% [83.4%, 95.4%] | 53% (36%-71%) | 5.4 (3.5-9.3) | (never says wrong words) | - | - | 8.9% |

**Air TEST, full grid**

| rule | t | L | says target [95% CI] | by 50% drawn | frac drawn at target, median (IQR) | time s, median (IQR) | wrong words mean / median / max | >= 1 wrong [95% CI] | wrong before target | says nothing | top wrong pairs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| new (say any) | 0.5 | 1 | 92.2% [84.8%, 96.2%] | 45.6% | 51% (33%-70%) | 5.1 (3.3-9.1) | 3.78 / 4 / 8 | 96.7% [90.7%, 98.9%] | 88.9% | 0.0% | apple->lightning x3; apple->moon x3; bird->lightning x3; bird->moustache x3; bird->moon x3 |
| new (say any) | 0.7 | 1 | 82.2% [73.1%, 88.8%] | 35.6% | 56% (39%-73%) | 5.5 (3.6-9.0) | 1.97 / 2 / 6 | 93.3% [86.2%, 96.9%] | 76.7% | 1.1% | apple->moon x3; bird->moon x3; cloud->lightning x3; cloud->moustache x3; crown->hat x3 |
| new (say any) | 0.9 | 1 | 74.4% [64.6%, 82.3%] | 26.7% | 63% (41%-79%) | 6.0 (3.9-10.0) | 0.74 / 1 / 3 | 55.6% [45.3%, 65.4%] | 43.3% | 13.3% | apple->moon x3; snowman->moon x3; sun->moon x3; bird->moon x2; bird->tree x2 |
| new (say any) | 0.95 | 1 | 68.9% [58.7%, 77.5%] | 18.9% | 69% (50%-83%) | 6.5 (4.3-10.5) | 0.34 / 0 / 2 | 30.0% [21.5%, 40.1%] | 21.1% | 22.2% | snowman->moon x3; sun->moon x3; bird->moon x2; apple->moon x1; bird->moustache x1 |
| new (say any) | 0.99 | 1 | 50.0% [39.9%, 60.1%] | 7.8% | 73% (58%-84%) | 7.6 (4.8-10.5) | 0.04 / 0 / 1 | 4.4% [1.7%, 10.9%] | 2.2% | 47.8% | apple->moon x1; cloud->moustache x1; eye->moustache x1; lightning->moustache x1 |
| new (say any) | 0.5 | 3 | 91.1% [83.4%, 95.4%] | 43.3% | 53% (36%-71%) | 5.4 (3.5-9.3) | 2.29 / 2 / 5 | 97.8% [92.3%, 99.4%] | 88.9% | 0.0% | apple->moon x3; bird->moustache x3; bird->moon x3; bird->cloud x3; cloud->lightning x3 |
| new (say any) | 0.7 | 3 | 81.1% [71.8%, 87.9%] | 33.3% | 58% (40%-75%) | 5.6 (3.9-9.1) | 1.34 / 1 / 4 | 83.3% [74.3%, 89.6%] | 67.8% | 3.3% | apple->moon x3; bird->moon x3; cloud->moustache x3; duck->lightning x3; fish->moustache x3 |
| new (say any) | 0.9 | 3 | 74.4% [64.6%, 82.3%] | 25.6% | 64% (44%-82%) | 6.1 (4.2-10.3) | 0.43 / 0 / 3 | 34.4% [25.4%, 44.7%] | 25.6% | 16.7% | snowman->moon x3; sun->moon x3; bird->moon x2; bird->tree x2; cloud->moustache x2 |
| new (say any) | 0.95 | 3 | 67.8% [57.6%, 76.5%] | 15.6% | 71% (51%-85%) | 6.7 (4.4-10.5) | 0.18 / 0 / 1 | 17.8% [11.2%, 26.9%] | 11.1% | 25.6% | bird->moon x2; snowman->moon x2; sun->moon x2; apple->moon x1; cloud->moustache x1 |
| new (say any) | 0.99 | 3 | 46.7% [36.7%, 56.9%] | 7.8% | 75% (59%-85%) | 7.4 (4.7-10.0) | 0.00 / 0 / 0 | 0.0% [0.0%, 4.1%] | 0.0% | 53.3% | - |
| new (say any) | 0.5 | 5 | 91.1% [83.4%, 95.4%] | 38.9% | 55% (37%-73%) | 5.7 (3.7-9.7) | 1.72 / 2 / 4 | 91.1% [83.4%, 95.4%] | 82.2% | 0.0% | apple->moon x3; bird->moon x3; bird->cloud x3; cloud->moustache x3; crown->hat x3 |
| new (say any) | 0.7 | 5 | 80.0% [70.6%, 87.0%] | 30.0% | 60% (40%-78%) | 5.8 (4.0-9.4) | 0.94 / 1 / 3 | 68.9% [58.7%, 77.5%] | 54.4% | 5.6% | cloud->moustache x3; duck->lightning x3; fish->moustache x3; snowman->moon x3; star->lightning x3 |
| new (say any) | 0.9 | 5 | 74.4% [64.6%, 82.3%] | 23.3% | 64% (47%-83%) | 6.3 (4.5-10.5) | 0.31 / 0 / 2 | 28.9% [20.5%, 39.0%] | 22.2% | 18.9% | snowman->moon x3; bird->moon x2; bird->tree x2; cloud->moustache x2; eyeglasses->moon x2 |
| new (say any) | 0.95 | 5 | 65.6% [55.3%, 74.6%] | 14.4% | 72% (53%-85%) | 6.8 (4.7-10.6) | 0.10 / 0 / 1 | 10.0% [5.4%, 17.9%] | 6.7% | 31.1% | bird->moon x2; snowman->moon x2; cloud->moustache x1; eye->moon x1; house->pear x1 |
| new (say any) | 0.99 | 5 | 45.6% [35.7%, 55.8%] | 6.7% | 76% (60%-87%) | 7.8 (5.1-10.4) | 0.00 / 0 / 0 | 0.0% [0.0%, 4.1%] | 0.0% | 54.4% | - |
| **old (target only)** | 0.5 | 3 | 91.1% [83.4%, 95.4%] | 43.3% | 53% (36%-71%) | 5.4 (3.5-9.3) | 0.00 / 0 / 0 | 0.0% [0.0%, 4.1%] | 0.0% | 8.9% | - |

**Quick, Draw! test reference, full grid (fraction axis only)**

| rule | t | L | says target [95% CI] | by 50% drawn | frac drawn at target, median (IQR) | time s, median (IQR) | wrong words mean / median / max | >= 1 wrong [95% CI] | wrong before target | says nothing | top wrong pairs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| new (say any) | 0.5 | 1 | 92.9% [91.5%, 94.1%] | 38.1% | 57% (38%-73%) | - | 2.79 / 3 / 9 | 96.7% [95.6%, 97.5%] | 89.6% | 0.0% | sun->lightning x50; house->lightning x50; tree->lightning x50; fish->lightning x50; star->lightning x50 |
| new (say any) | 0.7 | 1 | 85.9% [84.0%, 87.5%] | 28.8% | 61% (45%-76%) | - | 1.20 / 1 / 6 | 71.0% [68.7%, 73.2%] | 58.2% | 1.3% | sun->moon x48; snowman->moon x46; apple->moon x42; smiley face->moon x35; cat->moon x35 |
| new (say any) | 0.9 | 1 | 71.4% [69.1%, 73.6%] | 15.9% | 69% (53%-82%) | - | 0.40 / 0 / 4 | 34.1% [31.7%, 36.5%] | 23.4% | 17.9% | sun->moon x39; snowman->moon x37; apple->moon x34; cat->moon x31; smiley face->moon x25 |
| new (say any) | 0.95 | 1 | 62.6% [60.1%, 65.0%] | 11.8% | 72% (56%-85%) | - | 0.25 / 0 / 2 | 23.0% [20.9%, 25.2%] | 14.0% | 28.4% | snowman->moon x36; sun->moon x29; cat->moon x27; apple->moon x27; smiley face->moon x21 |
| new (say any) | 0.99 | 1 | 40.9% [38.4%, 43.4%] | 4.6% | 77% (63%-89%) | - | 0.06 / 0 / 1 | 6.1% [5.0%, 7.4%] | 2.6% | 55.7% | apple->moon x12; smiley face->moon x9; snowman->moon x8; car->hat x7; cat->moon x6 |
| new (say any) | 0.5 | 3 | 88.2% [86.5%, 89.7%] | 25.3% | 65% (48%-79%) | - | 1.15 / 1 / 6 | 71.3% [69.0%, 73.6%] | 60.3% | 0.7% | sun->moon x47; snowman->moon x46; apple->moon x41; smiley face->moon x36; mug->cup x36 |
| new (say any) | 0.7 | 3 | 80.1% [78.0%, 82.1%] | 17.0% | 69% (54%-83%) | - | 0.59 / 0 / 4 | 47.5% [45.0%, 50.1%] | 35.1% | 7.4% | sun->moon x43; apple->moon x40; snowman->moon x38; cat->moon x33; smiley face->moon x31 |
| new (say any) | 0.9 | 3 | 64.0% [61.5%, 66.4%] | 8.5% | 75% (61%-88%) | - | 0.24 / 0 / 2 | 22.5% [20.4%, 24.6%] | 13.7% | 27.2% | snowman->moon x32; apple->moon x30; sun->moon x28; cat->moon x27; smiley face->moon x24 |
| new (say any) | 0.95 | 3 | 53.9% [51.3%, 56.4%] | 5.5% | 77% (64%-89%) | - | 0.14 / 0 / 2 | 13.7% [12.1%, 15.6%] | 7.5% | 39.9% | snowman->moon x23; apple->moon x20; sun->moon x19; smiley face->moon x19; cat->moon x18 |
| new (say any) | 0.99 | 3 | 32.1% [29.8%, 34.5%] | 1.8% | 82% (67%-91%) | - | 0.02 / 0 / 1 | 2.3% [1.7%, 3.2%] | 0.9% | 66.4% | smiley face->moon x6; car->hat x4; sun->moon x3; cloud->moustache x3; fish->moon x2 |
| new (say any) | 0.5 | 5 | 82.3% [80.3%, 84.2%] | 15.7% | 71% (55%-84%) | - | 0.67 / 1 / 4 | 51.9% [49.4%, 54.5%] | 38.0% | 3.7% | sun->moon x42; snowman->moon x40; apple->moon x40; cat->moon x32; smiley face->moon x31 |
| new (say any) | 0.7 | 5 | 72.7% [70.4%, 74.9%] | 10.2% | 75% (60%-88%) | - | 0.35 / 0 / 3 | 31.3% [29.0%, 33.7%] | 19.9% | 15.9% | sun->moon x38; apple->moon x36; snowman->moon x34; cat->moon x30; smiley face->moon x26 |
| new (say any) | 0.9 | 5 | 53.4% [50.9%, 55.9%] | 4.6% | 79% (66%-90%) | - | 0.14 / 0 / 2 | 13.7% [12.0%, 15.5%] | 6.8% | 39.7% | smiley face->moon x22; snowman->moon x20; apple->moon x20; sun->moon x17; cat->moon x15 |
| new (say any) | 0.95 | 5 | 44.9% [42.4%, 47.4%] | 2.6% | 81% (69%-91%) | - | 0.07 / 0 / 2 | 6.5% [5.3%, 7.8%] | 3.1% | 51.8% | smiley face->moon x12; apple->moon x12; sun->moon x10; snowman->moon x10; car->hat x8 |
| new (say any) | 0.99 | 5 | 23.8% [21.7%, 26.0%] | 0.7% | 84% (71%-93%) | - | 0.01 / 0 / 1 | 0.9% [0.5%, 1.5%] | 0.3% | 75.6% | car->hat x3; smiley face->moon x2; house->umbrella x1; tree->cloud x1; moon->smiley face x1 |
| **old (target only)** | 0.5 | 3 | 88.2% [86.5%, 89.7%] | 25.3% | 65% (48%-79%) | - | 0.00 / 0 / 0 | 0.0% [0.0%, 0.3%] | 0.0% | 11.8% | - |

**Sanity check (L = 1, last point vs single-shot calibration view):** single-shot = the finished drawing classified once, top-1 == target with p >= t (= coverage x selective accuracy in `calibration.md`). The replay must say the target in at least those drawings (it may say it earlier, or say it at a prefix even if the finished drawing is wrong).

| set | t | single-shot coverage | selective acc | single-shot correct & confident | replay L=1 says target | final correct & confident but NOT said (must be 0) |
|---|---|---|---|---|---|---|
| air | 0.5 | 79/90 = 87.8% | 92.4% | 73/90 | 83/90 | 0 |
| air | 0.7 | 71/90 = 78.9% | 94.4% | 67/90 | 74/90 | 0 |
| air | 0.9 | 58/90 = 64.4% | 100.0% | 58/90 | 67/90 | 0 |
| air | 0.95 | 50/90 = 55.6% | 100.0% | 50/90 | 62/90 | 0 |
| air | 0.99 | 30/90 = 33.3% | 100.0% | 30/90 | 45/90 | 0 |
| qd | 0.5 | 1353/1500 = 90.2% | 91.1% | 1233/1500 | 1394/1500 | 0 |
| qd | 0.7 | 1167/1500 = 77.8% | 96.2% | 1123/1500 | 1288/1500 | 0 |
| qd | 0.9 | 922/1500 = 61.5% | 99.0% | 913/1500 | 1071/1500 | 0 |
| qd | 0.95 | 796/1500 = 53.1% | 99.5% | 792/1500 | 939/1500 | 0 |
| qd | 0.99 | 500/1500 = 33.3% | 100.0% | 500/1500 | 613/1500 | 0 |

Replay probabilities vs a fresh `classify()` in the main process: max |dp| = 0.0e+00. Sanity PASS.

**Plain-language reading (air TEST, L = 3):**

1. Old rule (target only, 0.5 x 3): the AI would have locked on 91.1% of the drawings, at a median 52.8% of the points (5.4 s).
2. New rule at 0.95 x 3: it says the target on 67.8% [57.6%, 76.5%], at a median 70.9% of the points (6.7 s) vs 91.1% at 52.8% (5.4 s) for the old lock; it never says the target on 29/90 drawings.
3. On the way it blurts 0.18 wrong words per drawing on average; 17.8% of drawings get at least one, 11.1% get a wrong word before the right one, and it says nothing at all on 25.6%.
4. The same say-anything rule at 0.5 x 3 would say the target on 91.1% but blurt 2.29 wrong words per drawing (97.8% with >= 1): the threshold trades early, frequent wins for fewer false shouts.
5. These are finished drawings replayed without a human racing: live rounds end earlier when the friend guesses, so these rates are an upper bound on AI wins and on wrong words heard.

**Caveats:** (a) a replay of FINISHED drawings has no human racing and the drawer cannot react to the AI's wrong words (live, a drawer may add detail after a wrong shout); (b) live rounds end earlier when the human guesses, so the AI's win rate and wrong-word counts here are upper bounds for a given drawing; (c) the cadence is one classification per raw point (see above), the pen-down backfill (up to 3 points per classification) means live streaks can need slightly more ink than here; (d) the air test drawings were drawn without live feedback for this rule, and `data/air_rounds/` (biased: the player adapted to the live guesses) is deliberately not mixed in; (e) QD points are simplified and sparse, so QD fractions are not comparable 1:1 with air; (f) n = 90 air drawings: read the CIs.

Runtime: 73s total (classification air 29s, qd 14s on 12 worker processes, 1 thread each; rules 13s).
