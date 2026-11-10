# Day 5 STT benchmark

WAVs: `C:\Users\mathi\Documents\_Projects\air-pictionary\data\stt_bench` (38 utterances); cpu_threads=2, beam=1, int8, language=en, category initial_prompt, no camera running.

| Model | n | Match acc | Raw acc | STT median (ms) | STT p95 (ms) | Load (ms) | Warm-up (ms) | RSS after load (MB) |
|---|---|---|---|---|---|---|---|---|
| tiny.en | 38 | 76.3% | 73.7% | 872 | 1096 | 2020 | 847 | n/a |
| base.en | 38 | 68.4% | 65.8% | 1837 | 2253 | 1191 | 1687 | n/a |
| small.en | 38 | 65.8% | 63.2% | 7107 | 7613 | 3234 | 5656 | n/a |

Match acc = matcher category == expected; raw acc = normalised transcript == prompt.
Load includes the first-run download if the model was not cached. RSS is cumulative (models loaded in sequence in one process).

## Misses

- tiny.en: "key" -> "Go to the river." (matched: -)
- tiny.en: "dog" -> "Duck." (matched: duck)
- tiny.en: "mug" -> "Muck." (matched: -)
- tiny.en: "pear" -> "Fish." (matched: fish)
- tiny.en: "car" -> "Of course." (matched: -)
- tiny.en: "van" -> "Finn." (matched: -)
- tiny.en: "glasses" -> "Bless us." (matched: -)
- tiny.en: "dog, no, cat" -> "Duck, no." (matched: duck)
- tiny.en: "I think it's a car" -> "I think it's a cough." (matched: -)
- base.en: "tree" -> "Three." (matched: -)
- base.en: "key" -> "Gooder, umbrella." (matched: umbrella)
- base.en: "ladder" -> "Ladakh." (matched: -)
- base.en: "dog" -> "Duck." (matched: duck)
- base.en: "mug" -> "Muck." (matched: -)
- base.en: "pear" -> "Piff." (matched: -)
- base.en: "car" -> "Gosh." (matched: -)
- base.en: "van" -> "Fun." (matched: -)
- base.en: "bird" -> "But..." (matched: -)
- base.en: "hat" -> "Head." (matched: -)
- base.en: "glasses" -> "Plascs." (matched: -)
- base.en: "dog, no, cat" -> "Duck, no." (matched: duck)
- small.en: "tree" -> "Three." (matched: -)
- small.en: "star" -> "Stache." (matched: moustache)
- small.en: "key" -> "Gotta roll." (matched: -)
- small.en: "ladder" -> "Ladaach." (matched: -)
- small.en: "dog" -> "Duck." (matched: duck)
- small.en: "mug" -> "muck." (matched: -)
- small.en: "pear" -> "Bef." (matched: -)
- small.en: "car" -> "off." (matched: -)
- small.en: "van" -> "fen" (matched: -)
- small.en: "bird" -> "Burt." (matched: -)
- small.en: "glasses" -> "blesses" (matched: -)
- small.en: "dog, no, cat" -> "Duck, no." (matched: duck)
- small.en: "I think it's a car" -> "I think I took off." (matched: -)
