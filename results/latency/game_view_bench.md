# Game window render benchmark (1280x720)

- CPU: AMD Ryzen 7 5800H with Radeon Graphics; logical cores 16; Windows-11-10.0.26300-SP0, Python 3.13.15
- cv2 5.0.0, numpy 2.5.4; cv2.setNumThreads(1) (live default `--threads 1`)
- 600 timed renders per case after a 30-frame warm-up (skipped), 2 full runs; median / p95 in ms, run-to-run spread = |run1 - run2| / mean of the medians

| case | view | run1 median | run1 p95 | run2 median | run2 p95 | median spread |
|---|---|---|---|---|---|---|
| old_cached_canvas | old | 0.504 | 0.978 | 0.511 | 1.038 | 1% |
| old_cached_camera | old | 0.719 | 0.961 | 0.722 | 1.051 | 0% |
| old_uncached_canvas | old | 7.060 | 11.029 | 6.987 | 11.284 | 1% |
| old_uncached_camera | old | 2.321 | 2.656 | 2.321 | 2.704 | 0% |
| new_a_idle | new | 0.137 | 0.163 | 0.137 | 0.160 | 1% |
| new_b_canvas | new | 2.406 | 3.182 | 2.301 | 2.951 | 4% |
| new_c_camera | new | 1.355 | 1.669 | 1.350 | 1.618 | 0% |
| new_d_camera_tile_live | new | 3.008 | 3.995 | 3.006 | 3.851 | 0% |
| new_e1_new_ai_word | new | 2.787 | 3.423 | 2.814 | 3.578 | 1% |
| new_e2_result_confetti | new | 5.146 | 5.832 | 5.138 | 6.438 | 0% |

Reading (numbers from the run on the machine above, written after seeing them; the profile comes from `--profile CASE`):
1. Against the cached old view the new window costs more per frame: about 0.5-0.9 ms -> 1.4-1.6 ms (camera) and 0.7 -> 2.5-2.7 ms (canvas, growing strokes); with every live input changing (case d) ~3.0-3.9 / 3.7-5.8 ms median / p95; against the uncached old renderer (2.5-8 ms) it is the same order. Idle frames are 0.14 ms.
2. Where the time goes (cProfile): cv2.resize of the camera frame into the stage and the guesser tile (about half of d), then rounded-corner blends and blits; in the canvas case the full-frame copies and the incremental stroke polylines; the result scene (e2, ~5.3-6.0 / 5.7-7.1 ms) is the dim (`addWeighted` over the stage) plus confetti, and lasts 2 s once per round; a new AI word (e1, ~2.8-3.7 ms) costs no more than d.
3. Next to a ~20 ms hand-tracking stage (median 19-22 ms on the live call run) the worst frame is about a third of it and the steady frame about 15%; it runs in the main loop, so it adds to `busy` but does not change the ~30 fps budget (33 ms) while the sum stays under it.
4. Noise: run-to-run medians differ by up to ~10-20% on the small cases (sub-3 ms, Windows scheduler, boost clocks); read the old/new gap, not the second decimal. Not measured here: inside the live loop with MediaPipe contending for cores (use `play.py` busy / stage timers for that), a real window `imshow`.

Cases: `old_cached_canvas` = GuesserView (cached), canvas, growing strokes; `old_cached_camera` = GuesserView (cached), 640x480 camera changing; `old_uncached_canvas` = render_guesser_view (uncached), canvas, growing strokes; `old_uncached_camera` = render_guesser_view (uncached), 640x480 camera changing; `new_a_idle` = GameView, inputs unchanged; `new_b_canvas` = GameView, playing, canvas, growing strokes; `new_c_camera` = GameView, playing, 640x480 camera changing; `new_d_camera_tile_live` = GameView, (c) + 320x180 tile + ai_conf + voice level changing; `new_e1_new_ai_word` = GameView, (d)-like, 0-400 ms after a new wrong AI word; `new_e2_result_confetti` = GameView, result scene, first 2 s (confetti), camera + tile
