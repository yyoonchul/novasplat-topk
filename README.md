# NovaSplat-TopK

Two inference-time changes to [NovaSplat](https://github.com/POSE-Lab/novasplat), the strongest open model-free 6D pose method on HOPEv2. Keep three RANSAC poses instead of one, and stop refinement earlier. Nothing is retrained.

**Project page:** https://yyoonchul.github.io/novasplat-topk/ · **Report:** [`report/NovaSplat-TopK_report.pdf`](report/NovaSplat-TopK_report.pdf)

![One wrong pose fixed by a second RANSAC pose](docs/assets/case_can.png)

*RANSAC fits the wrong part of the can, and the original pipeline keeps only that pose. Keeping two more poses gives NovaSplat's own feature score a better option, which it prefers clearly: 142.1 against 65.5.*

| | NovaSplat | NovaSplat-TopK |
| --- | ---: | ---: |
| HOPEv2 test AP (BOP server) | 0.529 | **0.563** |
| HOPEv2 val AR | 0.755 | **0.797** |
| Time per image, val (L40S) | 60.2 s | **34.1 s** |

## Course and motivation

This is my part of a three-person term project for **Robot Vision** at Seoul National University, Fall 2026. The course covers how a robot perceives its surroundings with cameras: 3D reconstruction, object recognition, and tracking.

Our team took on a problem a manipulation robot meets every day: finding the 3D position and orientation of an object it has never seen and has no CAD model for. The robot gets a short reference video of the object, then has to find its 6D pose in a cluttered scene. This is the model-free track of the BOP Challenge. I took NovaSplat on HOPEv2 because it had the top model-free score there and its full code was public. The goal was to make it more accurate or faster without training anything.

## What changed

![Pipeline with the two changed stages](docs/assets/pipeline.svg)

- **Keep more RANSAC poses.** NovaSplat keeps only the RANSAC pose with the most inliers and scores five symmetry versions of it. When RANSAC fits the wrong part of the object, all five share the wrong position. The patch keeps up to three poses whose rotations differ by more than 30°, builds the same five versions of each, and lets NovaSplat's existing feature score pick from the 15. In the same run this fixed 48 clearly wrong poses and broke 8.
- **Stop refinement earlier.** The refiner stops after 5 steps without improvement instead of 30. Refinement time drops from 38.6 s to 11.3 s per image with almost no loss in accuracy. The authors' NovaSplat-Lite uses a similar shortcut. This project checks that it holds together with the extra poses.

Onboarding, detection (CNOS25), features, the score, and the refiner's loss are unchanged.

## Results

![HOPEv2 test AP from the BOP server](docs/assets/bop_test.svg)

The BOP server scored the hidden HOPEv2 test set (457 images) at AP 0.563 (MSSD 0.543, MSPD 0.583). The best public score on 2026-12-14 was 0.529 from the NovaSplat authors. The test gain, +0.034, is close to the validation gain in AP, +0.043. The submission is private, see [Limits](#limits).

Validation used HOPEv2 val with CNOS25 detections: 10 scenes, 50 images, 920 targets. Settings were tuned on scenes 1–5. Scenes 6–10 are the held-out check.

| Method | AR | AR, held-out | AP | Time per image |
| --- | ---: | ---: | ---: | ---: |
| NovaSplat (public code) | 0.755 | 0.768 | 0.726 | 60.2 s |
| + 3 RANSAC poses | 0.803 | 0.814 | 0.777 | 60.8 s |
| **+ early stop (NovaSplat-TopK)** | **0.797** | **0.812** | **0.769** | **34.1 s** |

![Time per image on HOPEv2 val](docs/assets/time.svg)

Before refinement, keeping 1, 2, 3, 4, or 5 RANSAC poses gave AR 0.738, 0.778, 0.787, 0.789, and 0.789, so the patch keeps three.

## Limits

- The final setting still loses 0.203 AR. Picking the wrong candidate when a good one exists costs 0.072, usually an object flipped by 180°. Limited precision, mostly a tilt of a few degrees, costs 0.063. Detection misses cost 0.047.
- Replacing the refiner with GoTrack or ICP made results worse.
- Onboarding took 15–23 minutes per object, longer than the BOP limit of 5 minutes. The test submission stays private until that is checked with the organizers.
- The 0.529 baseline is the authors' own submission. Their version was not rerun on the test set.

## Run it

This repository holds a patch, not a fork. You need the official NovaSplat repository at commit `8b36ea2`, its Docker image (`novasplat:cuda128`), its onboarding outputs (3DGS and templates), CNOS25 detections, and the HOPEv2 data.

```bash
# Write run_inference_final.py next to the patch. Stops if the official code does not match.
python3 patch/make_final.py <novasplat>/run_inference.py patch/run_inference_final.py

# Run HOPEv2 val with the final setting (3 poses, 30° apart, patience 5) inside the official image.
bash patch/run_final.sh <novasplat repo> <bop data dir with hopev2/> <output dir>
```

The reported numbers came from the experiment harness, which turns on the same two changes with environment variables. The patch was checked on CPU against that code: the same seed gives the same RANSAC poses. The patch itself was not rerun on GPU.

| Path | Contents |
| --- | --- |
| `patch/final.diff` | The change to the official `run_inference.py`, 46 changed lines |
| `patch/ransac_topk.py` | Keeps up to k RANSAC poses whose rotations differ by a minimum angle |
| `patch/make_final.py` | Applies the change to the official file |
| `patch/run_final.sh` | Docker command for the final setting |
| `results/bop_test_hopev2.json` | Scores returned by the BOP server |
| `report/` | Course report for this part (5 pages) |
| `tools/make_figures.py` | Builds the figures in `docs/assets/` |
| `docs/` | The GitHub Pages site |

## Credits

Built on NovaSplat (Floros et al., WACV; MIT license), CNOS, DINOv3, GeDi, and the BOP toolkit. Images come from the HOPE dataset (Tyree et al., IROS 2022). Experiments ran on an AWS GPU instance provided by the course.

## License

MIT. See [`LICENSE`](LICENSE). The patch contains portions of NovaSplat, which is also MIT-licensed; its notice is included in `LICENSE`.
