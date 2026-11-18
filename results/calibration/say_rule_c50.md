## AI 'says a word' rule: point-by-point replay of finished drawings

Model `cnn_28_aug_c50`, backend `onnx` (live default), driven through the real `airdraw.game.rounds.Game` (any label is said once top-1 at p >= t for L consecutive classifications, each label once, the target ends the round). Cadence: one classification per new raw point (play.py classifies when the drawing changed, ~1 per camera frame while the pen is down); pen-up pauses add none; pen-down backfill / pen-up tail drop not modelled. Air = frozen TEST set data/air (n = 150, report only); QD = Quick, Draw! test split, 50/class, seed 0 (n = 1500; simplified strokes: no time, much sparser points than raw air, so one classification = more ink). Wilson 95% CIs. Fraction = points drawn when the target is said / all points; time = seconds since the first point (pen-up pauses included). IQR in brackets (q1-q3) over the drawings where the target was said.

**Headline: air TEST, L = 3 (live default), new rule vs the old rule**

| rule | t | says target [95% CI] | frac drawn median (IQR) | time s median (IQR) | wrong words mean | >= 1 wrong [95% CI] | wrong before target | says nothing |
|---|---|---|---|---|---|---|---|---|
| new | 0.5 | 96.0% [91.5%, 98.2%] | 59% (40%-79%) | 6.3 (4.0-9.9) | 2.15 | 87.3% [81.1%, 91.7%] | 83.3% | 0.0% |
| new | 0.7 | 92.7% [87.3%, 95.9%] | 67% (46%-81%) | 7.0 (4.5-10.5) | 1.32 | 76.0% [68.6%, 82.1%] | 69.3% | 0.7% |
| new | 0.9 | 83.3% [76.6%, 88.4%] | 74% (50%-86%) | 7.2 (5.0-10.9) | 0.53 | 42.7% [35.0%, 50.7%] | 37.3% | 11.3% |
| new | 0.95 | 76.0% [68.6%, 82.1%] | 74% (54%-88%) | 7.2 (5.2-10.5) | 0.27 | 26.0% [19.6%, 33.6%] | 22.0% | 20.0% |
| new | 0.99 | 62.0% [54.0%, 69.4%] | 71% (57%-87%) | 7.3 (5.4-10.5) | 0.06 | 6.0% [3.2%, 11.0%] | 4.7% | 36.7% |
| old (target only) | 0.5 | 96.0% [91.5%, 98.2%] | 59% (40%-79%) | 6.3 (4.0-9.9) | (never says wrong words) | - | - | 4.0% |

**Air TEST, full grid**

| rule | t | L | says target [95% CI] | by 50% drawn | frac drawn at target, median (IQR) | time s, median (IQR) | wrong words mean / median / max | >= 1 wrong [95% CI] | wrong before target | says nothing | top wrong pairs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| new (say any) | 0.5 | 1 | 96.0% [91.5%, 98.2%] | 42.0% | 57% (35%-76%) | 5.9 (3.5-9.2) | 3.64 / 4 / 9 | 97.3% [93.3%, 99.0%] | 93.3% | 0.0% | apple->moon x3; beard->lightning x3; beard->diamond x3; bird->banana x3; clock->moon x3 |
| new (say any) | 0.7 | 1 | 93.3% [88.2%, 96.3%] | 32.7% | 65% (41%-79%) | 6.6 (4.2-10.1) | 2.13 / 2 / 5 | 90.0% [84.2%, 93.8%] | 83.3% | 0.0% | apple->moon x3; beard->lightning x3; beard->diamond x3; clock->moon x3; cloud->moustache x3 |
| new (say any) | 0.9 | 1 | 84.7% [78.0%, 89.6%] | 23.3% | 72% (47%-85%) | 6.8 (4.7-10.8) | 0.84 / 1 / 4 | 56.7% [48.7%, 64.3%] | 48.0% | 6.7% | beard->lightning x3; beard->diamond x3; cloud->moustache x3; compass->banana x3; flower->fork x3 |
| new (say any) | 0.95 | 1 | 78.0% [70.7%, 83.9%] | 18.7% | 72% (51%-86%) | 7.0 (5.0-10.6) | 0.49 / 0 / 2 | 41.3% [33.8%, 49.3%] | 32.7% | 13.3% | beard->diamond x3; cloud->moustache x3; flower->fork x3; spoon->ear x3; sun->apple x3 |
| new (say any) | 0.99 | 1 | 62.0% [54.0%, 69.4%] | 11.3% | 70% (56%-86%) | 7.0 (5.2-10.4) | 0.11 / 0 / 1 | 10.7% [6.7%, 16.6%] | 6.7% | 34.0% | beard->diamond x1; car->eyeglasses x1; clock->ear x1; cloud->moustache x1; dog->lightning x1 |
| new (say any) | 0.5 | 3 | 96.0% [91.5%, 98.2%] | 38.0% | 59% (40%-79%) | 6.3 (4.0-9.9) | 2.15 / 2 / 6 | 87.3% [81.1%, 91.7%] | 83.3% | 0.0% | apple->moon x3; beard->diamond x3; clock->moon x3; cloud->moustache x3; compass->banana x3 |
| new (say any) | 0.7 | 3 | 92.7% [87.3%, 95.9%] | 30.0% | 67% (46%-81%) | 7.0 (4.5-10.5) | 1.32 / 1 / 4 | 76.0% [68.6%, 82.1%] | 69.3% | 0.7% | apple->moon x3; beard->diamond x3; clock->moon x3; cloud->moustache x3; compass->banana x3 |
| new (say any) | 0.9 | 3 | 83.3% [76.6%, 88.4%] | 20.7% | 74% (50%-86%) | 7.2 (5.0-10.9) | 0.53 / 0 / 3 | 42.7% [35.0%, 50.7%] | 37.3% | 11.3% | beard->diamond x3; cloud->moustache x3; compass->banana x3; sun->apple x3; clock->moon x2 |
| new (say any) | 0.95 | 3 | 76.0% [68.6%, 82.1%] | 16.7% | 74% (54%-88%) | 7.2 (5.2-10.5) | 0.27 / 0 / 2 | 26.0% [19.6%, 33.6%] | 22.0% | 20.0% | beard->diamond x3; sun->apple x3; clock->moon x2; cloud->moustache x2; cookie->banana x2 |
| new (say any) | 0.99 | 3 | 62.0% [54.0%, 69.4%] | 10.7% | 71% (57%-87%) | 7.3 (5.4-10.5) | 0.06 / 0 / 1 | 6.0% [3.2%, 11.0%] | 4.7% | 36.7% | beard->diamond x1; car->eyeglasses x1; eye->donut x1; hamburger->house x1; ice cream->eyeglasses x1 |
| new (say any) | 0.5 | 5 | 96.0% [91.5%, 98.2%] | 34.7% | 62% (42%-80%) | 6.6 (4.3-10.3) | 1.65 / 2 / 6 | 83.3% [76.6%, 88.4%] | 79.3% | 0.0% | apple->moon x3; beard->diamond x3; clock->moon x3; cloud->moustache x3; compass->banana x3 |
| new (say any) | 0.7 | 5 | 92.0% [86.5%, 95.4%] | 26.0% | 69% (47%-83%) | 7.1 (4.6-10.8) | 1.07 / 1 / 4 | 68.7% [60.9%, 75.5%] | 62.0% | 1.3% | beard->diamond x3; clock->moon x3; cloud->moustache x3; compass->banana x3; compass->clock x3 |
| new (say any) | 0.9 | 5 | 82.0% [75.1%, 87.3%] | 18.0% | 75% (51%-88%) | 7.3 (5.2-10.9) | 0.39 / 0 / 2 | 34.7% [27.5%, 42.6%] | 30.0% | 13.3% | beard->diamond x3; cloud->moustache x3; sun->apple x3; clock->moon x2; compass->banana x2 |
| new (say any) | 0.95 | 5 | 75.3% [67.9%, 81.5%] | 13.3% | 75% (55%-90%) | 7.4 (5.2-10.7) | 0.19 / 0 / 2 | 18.7% [13.2%, 25.7%] | 16.0% | 22.0% | beard->diamond x3; sun->apple x3; cloud->moustache x2; cookie->banana x2; car->eyeglasses x1 |
| new (say any) | 0.99 | 5 | 61.3% [53.3%, 68.8%] | 8.7% | 73% (57%-88%) | 7.6 (5.5-10.8) | 0.05 / 0 / 1 | 4.7% [2.3%, 9.3%] | 3.3% | 37.3% | beard->diamond x1; car->eyeglasses x1; eye->donut x1; ice cream->eyeglasses x1; star->lightning x1 |
| **old (target only)** | 0.5 | 3 | 96.0% [91.5%, 98.2%] | 38.0% | 59% (40%-79%) | 6.3 (4.0-9.9) | 0.00 / 0 / 0 | 0.0% [0.0%, 2.5%] | 0.0% | 4.0% | - |

**Quick, Draw! test reference, full grid (fraction axis only)**

| rule | t | L | says target [95% CI] | by 50% drawn | frac drawn at target, median (IQR) | time s, median (IQR) | wrong words mean / median / max | >= 1 wrong [95% CI] | wrong before target | says nothing | top wrong pairs |
|---|---|---|---|---|---|---|---|---|---|---|---|
| new (say any) | 0.5 | 1 | 96.3% [95.2%, 97.1%] | 38.5% | 57% (42%-70%) | - | 1.86 / 2 / 9 | 83.9% [82.0%, 85.7%] | 80.3% | 0.1% | snowman->moon x49; mug->cup x46; sun->moon x44; ice cream->diamond x40; apple->ear x37 |
| new (say any) | 0.7 | 1 | 92.9% [91.5%, 94.1%] | 29.9% | 61% (47%-73%) | - | 1.04 / 1 / 6 | 65.7% [63.2%, 68.0%] | 59.3% | 0.7% | sun->moon x42; snowman->moon x42; mug->cup x40; ice cream->diamond x37; cat->moon x31 |
| new (say any) | 0.9 | 1 | 83.4% [81.4%, 85.2%] | 18.4% | 66% (53%-78%) | - | 0.46 / 0 / 3 | 38.9% [36.5%, 41.4%] | 31.9% | 9.5% | ice cream->diamond x27; snowman->moon x24; apple->ear x23; sun->moon x21; smiley face->moon x20 |
| new (say any) | 0.95 | 1 | 78.4% [76.2%, 80.4%] | 13.5% | 69% (57%-81%) | - | 0.26 / 0 / 3 | 22.9% [20.9%, 25.1%] | 18.1% | 16.7% | ice cream->diamond x21; apple->ear x17; cat->moon x12; smiley face->moon x11; snowman->moon x10 |
| new (say any) | 0.99 | 1 | 65.9% [63.5%, 68.3%] | 6.9% | 75% (62%-86%) | - | 0.05 / 0 / 2 | 5.1% [4.1%, 6.3%] | 3.4% | 32.4% | ice cream->diamond x12; apple->ear x7; car->hat x6; cloud->moustache x4; key->donut x3 |
| new (say any) | 0.5 | 3 | 93.3% [92.0%, 94.5%] | 24.1% | 65% (50%-77%) | - | 0.97 / 1 / 6 | 65.5% [63.0%, 67.8%] | 59.4% | 0.6% | mug->cup x45; sun->moon x42; snowman->moon x42; ice cream->diamond x38; cat->moon x32 |
| new (say any) | 0.7 | 3 | 88.1% [86.3%, 89.6%] | 18.0% | 68% (54%-80%) | - | 0.61 / 0 / 4 | 48.7% [46.1%, 51.2%] | 40.4% | 3.7% | mug->cup x38; ice cream->diamond x35; snowman->moon x32; sun->moon x31; smiley face->moon x26 |
| new (say any) | 0.9 | 3 | 77.2% [75.0%, 79.3%] | 9.9% | 72% (60%-84%) | - | 0.22 / 0 / 3 | 20.4% [18.4%, 22.5%] | 15.7% | 18.1% | ice cream->diamond x21; apple->ear x17; smiley face->moon x15; snowman->moon x12; cat->moon x12 |
| new (say any) | 0.95 | 3 | 70.8% [68.4%, 73.0%] | 6.7% | 75% (63%-87%) | - | 0.10 / 0 / 2 | 10.1% [8.7%, 11.8%] | 7.0% | 26.1% | ice cream->diamond x17; apple->ear x11; car->hat x8; smiley face->moon x7; cat->moon x5 |
| new (say any) | 0.99 | 3 | 57.4% [54.9%, 59.9%] | 3.7% | 81% (68%-91%) | - | 0.03 / 0 / 1 | 2.7% [2.0%, 3.7%] | 1.7% | 41.6% | apple->ear x5; cloud->moustache x4; ice cream->diamond x4; car->hat x4; tree->cloud x2 |
| new (say any) | 0.5 | 5 | 88.8% [87.1%, 90.3%] | 14.4% | 71% (56%-83%) | - | 0.64 / 1 / 5 | 50.3% [47.8%, 52.9%] | 42.3% | 3.1% | mug->cup x41; sun->moon x37; snowman->moon x35; ice cream->diamond x34; smiley face->moon x29 |
| new (say any) | 0.7 | 5 | 82.2% [80.2%, 84.1%] | 10.4% | 74% (60%-85%) | - | 0.37 / 0 / 3 | 33.5% [31.1%, 35.9%] | 25.1% | 9.4% | mug->cup x30; ice cream->diamond x28; apple->ear x24; snowman->moon x23; sun->moon x21 |
| new (say any) | 0.9 | 5 | 68.9% [66.5%, 71.2%] | 5.6% | 78% (65%-88%) | - | 0.11 / 0 / 2 | 11.1% [9.6%, 12.8%] | 7.6% | 27.6% | ice cream->diamond x17; smiley face->moon x9; cat->moon x9; apple->ear x9; car->hat x9 |
| new (say any) | 0.95 | 5 | 62.5% [60.1%, 64.9%] | 3.9% | 81% (68%-90%) | - | 0.05 / 0 / 2 | 5.0% [4.0%, 6.2%] | 3.1% | 35.5% | ice cream->diamond x11; apple->ear x7; car->hat x5; cloud->moustache x4; eye->moustache x3 |
| new (say any) | 0.99 | 5 | 46.7% [44.2%, 49.3%] | 1.8% | 83% (72%-92%) | - | 0.02 / 0 / 1 | 1.6% [1.1%, 2.4%] | 1.1% | 52.7% | cloud->moustache x3; apple->ear x3; car->hat x3; tree->cloud x2; lightning->cloud x2 |
| **old (target only)** | 0.5 | 3 | 93.3% [92.0%, 94.5%] | 24.1% | 65% (50%-77%) | - | 0.00 / 0 / 0 | 0.0% [0.0%, 0.3%] | 0.0% | 6.7% | - |

**Sanity check (L = 1, last point vs single-shot calibration view):** single-shot = the finished drawing classified once, top-1 == target with p >= t (= coverage x selective accuracy in `calibration.md`). The replay must say the target in at least those drawings (it may say it earlier, or say it at a prefix even if the finished drawing is wrong).

| set | t | single-shot coverage | selective acc | single-shot correct & confident | replay L=1 says target | final correct & confident but NOT said (must be 0) |
|---|---|---|---|---|---|---|
| air | 0.5 | 146/150 = 97.3% | 95.9% | 140/150 | 144/150 | 0 |
| air | 0.7 | 140/150 = 93.3% | 97.9% | 137/150 | 140/150 | 0 |
| air | 0.9 | 118/150 = 78.7% | 99.2% | 117/150 | 127/150 | 0 |
| air | 0.95 | 108/150 = 72.0% | 99.1% | 107/150 | 117/150 | 0 |
| air | 0.99 | 82/150 = 54.7% | 98.8% | 81/150 | 93/150 | 0 |
| qd | 0.5 | 1445/1500 = 96.3% | 93.3% | 1348/1500 | 1444/1500 | 0 |
| qd | 0.7 | 1311/1500 = 87.4% | 96.5% | 1265/1500 | 1394/1500 | 0 |
| qd | 0.9 | 1132/1500 = 75.5% | 99.3% | 1124/1500 | 1251/1500 | 0 |
| qd | 0.95 | 1057/1500 = 70.5% | 99.7% | 1054/1500 | 1176/1500 | 0 |
| qd | 0.99 | 878/1500 = 58.5% | 99.9% | 877/1500 | 989/1500 | 0 |

Replay probabilities vs a fresh `classify()` in the main process: max |dp| = 0.0e+00. Sanity PASS.

**Plain-language reading (air TEST, L = 3):**

1. Old rule (target only, 0.5 x 3): the AI would have locked on 96.0% of the drawings, at a median 59.2% of the points (6.3 s).
2. New rule at 0.95 x 3: it says the target on 76.0% [68.6%, 82.1%], at a median 73.5% of the points (7.2 s) vs 96.0% at 59.2% (6.3 s) for the old lock; it never says the target on 36/150 drawings.
3. On the way it blurts 0.27 wrong words per drawing on average; 26.0% of drawings get at least one, 22.0% get a wrong word before the right one, and it says nothing at all on 20.0%.
4. The same say-anything rule at 0.5 x 3 would say the target on 96.0% but blurt 2.15 wrong words per drawing (87.3% with >= 1): the threshold trades early, frequent wins for fewer false shouts.
5. These are finished drawings replayed without a human racing: live rounds end earlier when the friend guesses, so these rates are an upper bound on AI wins and on wrong words heard.

**Caveats:** (a) a replay of FINISHED drawings has no human racing and the drawer cannot react to the AI's wrong words (live, a drawer may add detail after a wrong shout); (b) live rounds end earlier when the human guesses, so the AI's win rate and wrong-word counts here are upper bounds for a given drawing; (c) the cadence is one classification per raw point (see above), the pen-down backfill (up to 3 points per classification) means live streaks can need slightly more ink than here; (d) the air test drawings were drawn without live feedback for this rule, and `data/air_rounds/` (biased: the player adapted to the live guesses) is deliberately not mixed in; (e) QD points are simplified and sparse, so QD fractions are not comparable 1:1 with air; (f) n = 90 air drawings: read the CIs.

Runtime: 95s total (classification air 36s, qd 16s on 12 worker processes, 1 thread each; rules 19s).
