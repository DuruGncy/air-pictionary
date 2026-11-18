# Day 5 paired comparison: clean GRU vs augmented GRU (and vs augmented CNN)

Filter `none`. Per-drawing rows from eval_air.py CSVs; exact McNemar on discordant pairs; paired bootstrap of mean p(true).

## rnn_seq vs rnn_seq_aug, air_test

| | rnn_seq_aug correct | rnn_seq_aug wrong |
|---|---|---|
| rnn_seq correct | 57 | 4 |
| rnn_seq wrong | 19 | 10 |

Top-1: rnn_seq 61/90, rnn_seq_aug 76/90. Discordant: rnn_seq-only 4, rnn_seq_aug-only 19. Exact McNemar two-sided p = 0.0026.
Mean p(true): rnn_seq 0.627, rnn_seq_aug 0.777; paired difference (rnn_seq_aug - rnn_seq) +0.150, bootstrap 95% CI [+0.087, +0.215] (10k resamples, seed 0).

| drawing | word | rnn_seq top1 (p) | rnn_seq p(true) | rnn_seq_aug top1 (p) | rnn_seq_aug p(true) | who is right |
|---|---|---|---|---|---|---|
| apple.ndjson#1 | apple | snowman (0.77) | 0.08 | apple (0.85) | 0.85 | rnn_seq_aug |
| car.ndjson#1 | car | car (0.92) | 0.92 | van (0.56) | 0.44 | rnn_seq |
| cat.ndjson#2 | cat | dog (0.55) | 0.22 | cat (0.66) | 0.66 | rnn_seq_aug |
| crown.ndjson#1 | crown | cloud (0.48) | 0.29 | crown (0.99) | 0.99 | rnn_seq_aug |
| cup.ndjson#0 | cup | key (0.98) | 0.00 | cup (0.84) | 0.84 | rnn_seq_aug |
| duck.ndjson#0 | duck | cloud (0.36) | 0.25 | duck (0.38) | 0.38 | rnn_seq_aug |
| duck.ndjson#1 | duck | cloud (0.99) | 0.00 | duck (0.56) | 0.56 | rnn_seq_aug |
| eye.ndjson#2 | eye | eye (0.53) | 0.53 | moon (0.81) | 0.10 | rnn_seq |
| eyeglasses.ndjson#0 | eyeglasses | key (0.76) | 0.12 | eyeglasses (0.76) | 0.76 | rnn_seq_aug |
| eyeglasses.ndjson#1 | eyeglasses | key (0.62) | 0.15 | eyeglasses (0.55) | 0.55 | rnn_seq_aug |
| eyeglasses.ndjson#2 | eyeglasses | key (0.66) | 0.32 | eyeglasses (0.92) | 0.92 | rnn_seq_aug |
| house.ndjson#0 | house | dog (0.77) | 0.07 | house (1.00) | 1.00 | rnn_seq_aug |
| house.ndjson#1 | house | pear (0.91) | 0.04 | house (0.92) | 0.92 | rnn_seq_aug |
| house.ndjson#2 | house | duck (0.72) | 0.07 | house (0.99) | 0.99 | rnn_seq_aug |
| ice cream.ndjson#0 | ice cream | lightning (0.76) | 0.13 | ice cream (0.89) | 0.89 | rnn_seq_aug |
| ice cream.ndjson#1 | ice cream | bird (0.33) | 0.21 | ice cream (0.92) | 0.92 | rnn_seq_aug |
| key.ndjson#0 | key | cloud (0.47) | 0.24 | key (0.99) | 0.99 | rnn_seq_aug |
| key.ndjson#1 | key | key (0.40) | 0.40 | dog (0.72) | 0.20 | rnn_seq |
| ladder.ndjson#0 | ladder | lightning (0.27) | 0.25 | ladder (0.95) | 0.95 | rnn_seq_aug |
| mug.ndjson#0 | mug | fish (0.36) | 0.18 | mug (0.57) | 0.57 | rnn_seq_aug |
| star.ndjson#2 | star | dog (0.50) | 0.35 | star (0.96) | 0.96 | rnn_seq_aug |
| tree.ndjson#1 | tree | tree (0.51) | 0.51 | umbrella (0.57) | 0.35 | rnn_seq |
| van.ndjson#0 | van | car (0.75) | 0.01 | van (0.57) | 0.57 | rnn_seq_aug |

## cnn_28_aug vs rnn_seq_aug, air_test

| | rnn_seq_aug correct | rnn_seq_aug wrong |
|---|---|---|
| cnn_28_aug correct | 74 | 12 |
| cnn_28_aug wrong | 2 | 2 |

Top-1: cnn_28_aug 86/90, rnn_seq_aug 76/90. Discordant: cnn_28_aug-only 12, rnn_seq_aug-only 2. Exact McNemar two-sided p = 0.0129.
Mean p(true): cnn_28_aug 0.908, rnn_seq_aug 0.777; paired difference (rnn_seq_aug - cnn_28_aug) -0.130, bootstrap 95% CI [-0.192, -0.074] (10k resamples, seed 0).

| drawing | word | cnn_28_aug top1 (p) | cnn_28_aug p(true) | rnn_seq_aug top1 (p) | rnn_seq_aug p(true) | who is right |
|---|---|---|---|---|---|---|
| bird.ndjson#2 | bird | bird (0.92) | 0.92 | duck (0.53) | 0.07 | cnn_28_aug |
| car.ndjson#2 | car | car (0.63) | 0.63 | van (0.92) | 0.08 | cnn_28_aug |
| cat.ndjson#0 | cat | cat (0.63) | 0.63 | dog (0.44) | 0.37 | cnn_28_aug |
| cat.ndjson#1 | cat | cat (0.99) | 0.99 | eye (0.94) | 0.00 | cnn_28_aug |
| cup.ndjson#2 | cup | ladder (0.70) | 0.12 | cup (0.85) | 0.85 | rnn_seq_aug |
| duck.ndjson#1 | duck | bird (0.64) | 0.36 | duck (0.56) | 0.56 | rnn_seq_aug |
| eye.ndjson#2 | eye | eye (0.41) | 0.41 | moon (0.81) | 0.10 | cnn_28_aug |
| key.ndjson#1 | key | key (0.95) | 0.95 | dog (0.72) | 0.20 | cnn_28_aug |
| ladder.ndjson#1 | ladder | ladder (0.97) | 0.97 | dog (0.32) | 0.03 | cnn_28_aug |
| ladder.ndjson#2 | ladder | ladder (1.00) | 1.00 | star (0.44) | 0.06 | cnn_28_aug |
| pear.ndjson#0 | pear | pear (1.00) | 1.00 | key (0.98) | 0.01 | cnn_28_aug |
| smiley face.ndjson#2 | smiley face | smiley face (0.88) | 0.88 | hat (0.27) | 0.22 | cnn_28_aug |
| snowman.ndjson#0 | snowman | snowman (0.77) | 0.77 | key (0.59) | 0.04 | cnn_28_aug |
| tree.ndjson#1 | tree | tree (0.79) | 0.79 | umbrella (0.57) | 0.35 | cnn_28_aug |

## cnn_28_aug vs rnn_seq, air_test

| | rnn_seq correct | rnn_seq wrong |
|---|---|---|
| cnn_28_aug correct | 59 | 27 |
| cnn_28_aug wrong | 2 | 2 |

Top-1: cnn_28_aug 86/90, rnn_seq 61/90. Discordant: cnn_28_aug-only 27, rnn_seq-only 2. Exact McNemar two-sided p = 0.0000.
Mean p(true): cnn_28_aug 0.908, rnn_seq 0.627; paired difference (rnn_seq - cnn_28_aug) -0.280, bootstrap 95% CI [-0.362, -0.199] (10k resamples, seed 0).

| drawing | word | cnn_28_aug top1 (p) | cnn_28_aug p(true) | rnn_seq top1 (p) | rnn_seq p(true) | who is right |
|---|---|---|---|---|---|---|
| apple.ndjson#1 | apple | apple (0.95) | 0.95 | snowman (0.77) | 0.08 | cnn_28_aug |
| bird.ndjson#2 | bird | bird (0.92) | 0.92 | duck (0.78) | 0.14 | cnn_28_aug |
| car.ndjson#1 | car | ice cream (0.44) | 0.02 | car (0.92) | 0.92 | rnn_seq |
| car.ndjson#2 | car | car (0.63) | 0.63 | van (0.92) | 0.08 | cnn_28_aug |
| cat.ndjson#0 | cat | cat (0.63) | 0.63 | dog (0.83) | 0.09 | cnn_28_aug |
| cat.ndjson#1 | cat | cat (0.99) | 0.99 | eye (0.85) | 0.00 | cnn_28_aug |
| cat.ndjson#2 | cat | cat (1.00) | 1.00 | dog (0.55) | 0.22 | cnn_28_aug |
| crown.ndjson#1 | crown | crown (1.00) | 1.00 | cloud (0.48) | 0.29 | cnn_28_aug |
| cup.ndjson#0 | cup | cup (0.90) | 0.90 | key (0.98) | 0.00 | cnn_28_aug |
| cup.ndjson#2 | cup | ladder (0.70) | 0.12 | cup (0.96) | 0.96 | rnn_seq |
| duck.ndjson#0 | duck | duck (0.55) | 0.55 | cloud (0.36) | 0.25 | cnn_28_aug |
| eyeglasses.ndjson#0 | eyeglasses | eyeglasses (1.00) | 1.00 | key (0.76) | 0.12 | cnn_28_aug |
| eyeglasses.ndjson#1 | eyeglasses | eyeglasses (0.93) | 0.93 | key (0.62) | 0.15 | cnn_28_aug |
| eyeglasses.ndjson#2 | eyeglasses | eyeglasses (0.97) | 0.97 | key (0.66) | 0.32 | cnn_28_aug |
| house.ndjson#0 | house | house (1.00) | 1.00 | dog (0.77) | 0.07 | cnn_28_aug |
| house.ndjson#1 | house | house (1.00) | 1.00 | pear (0.91) | 0.04 | cnn_28_aug |
| house.ndjson#2 | house | house (1.00) | 1.00 | duck (0.72) | 0.07 | cnn_28_aug |
| ice cream.ndjson#0 | ice cream | ice cream (1.00) | 1.00 | lightning (0.76) | 0.13 | cnn_28_aug |
| ice cream.ndjson#1 | ice cream | ice cream (1.00) | 1.00 | bird (0.33) | 0.21 | cnn_28_aug |
| key.ndjson#0 | key | key (0.80) | 0.80 | cloud (0.47) | 0.24 | cnn_28_aug |
| ladder.ndjson#0 | ladder | ladder (1.00) | 1.00 | lightning (0.27) | 0.25 | cnn_28_aug |
| ladder.ndjson#1 | ladder | ladder (0.97) | 0.97 | dog (0.59) | 0.00 | cnn_28_aug |
| ladder.ndjson#2 | ladder | ladder (1.00) | 1.00 | lightning (0.41) | 0.01 | cnn_28_aug |
| mug.ndjson#0 | mug | mug (0.73) | 0.73 | fish (0.36) | 0.18 | cnn_28_aug |
| pear.ndjson#0 | pear | pear (1.00) | 1.00 | key (1.00) | 0.00 | cnn_28_aug |
| smiley face.ndjson#2 | smiley face | smiley face (0.88) | 0.88 | duck (0.81) | 0.04 | cnn_28_aug |
| snowman.ndjson#0 | snowman | snowman (0.77) | 0.77 | key (0.75) | 0.01 | cnn_28_aug |
| star.ndjson#2 | star | star (1.00) | 1.00 | dog (0.50) | 0.35 | cnn_28_aug |
| van.ndjson#0 | van | van (0.94) | 0.94 | car (0.75) | 0.01 | cnn_28_aug |
