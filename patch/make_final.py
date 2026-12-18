"""Build run_inference_final.py = official NovaSplat run_inference.py (commit 8b36ea2) + the two final changes.

usage: python3 make_final.py <official run_inference.py> <out run_inference_final.py>

Every edit is anchored on an exact string of the official file and must match exactly once, otherwise the script
stops. The official file is never modified. New command-line options (defaults reproduce the official code):
  --ransac-topk K             RANSAC solutions to keep (official 1, final 3)
  --ransac-min-deg D          min rotation difference between kept solutions (30)
  --refinement-patience P     stop refinement after P iterations without improvement (official 30, final 5)
  --seed S                    seed torch before each sample's RANSAC (the reported runs used 0; official: unseeded)
"""
import sys
from pathlib import Path

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
s = src.read_text()


def rep(old, new):
    global s
    n = s.count(old)
    assert n == 1, f"anchor found {n} times (expected 1): {old[:80]!r}"
    s = s.replace(old, new)


# 1. import the RANSAC top-K helper (ransac_topk.py sits next to this file)
rep("from novasplat.datasets.bop import BOPValDataset\n",
    "from novasplat.datasets.bop import BOPValDataset\nfrom ransac_topk import topk_solutions  # final: change 1\n")

# 2. run() takes the new settings
rep("""    icp_method: str = "point_to_point",
):""", """    icp_method: str = "point_to_point",
    ransac_topk: int = 1,
    ransac_min_deg: float = 30.0,
    refinement_patience: int = 30,
    seed: int | None = None,
):""")

# 3. change 2: refinement early-stopping patience
rep("""                    optimizer_config=OptimizerConfig(
                        geo_weight=refinement_geo_weight,""", """                    optimizer_config=OptimizerConfig(
                        early_stopping_patience=refinement_patience,  # final: change 2 (official 30)
                        geo_weight=refinement_geo_weight,""")

# 4. optional seed before RANSAC (same formula as the experiment harness)
rep("""            try:
                rotation, translation = geometry_ransac_se3(
                    keypoints_a, keypoints_b, idx_1, idx_2
                )
""", """            if seed is not None:
                torch.manual_seed(seed * 1_000_003 + int(global_idx))
            try:
                rotation, translation = geometry_ransac_se3(
                    keypoints_a, keypoints_b, idx_1, idx_2
                )
""")

# 5. change 1: keep up to K RANSAC solutions
rep("""                rotation, translation = least_squares_se3(
                    keypoints_a, keypoints_b, idx_1, idx_2
                )

            device = rotation.device
""", """                rotation, translation = least_squares_se3(
                    keypoints_a, keypoints_b, idx_1, idx_2
                )
            # final: change 1, official solution first, then up to K-1 RANSAC solutions >min_deg apart
            solutions = topk_solutions(keypoints_a, keypoints_b, idx_1, idx_2, rotation, translation,
                                       k=ransac_topk, min_deg=ransac_min_deg)

            device = rotation.device
""")

# 6. the 5 official symmetry hypotheses for every solution, each with its own translation
rep("""            hypotheses = [
                rotation,
                rotation @ rotZ_90,
                rotation @ rotZ_180,
                rotation @ rotZ_270,
                rotation @ rotY_180,
            ]
""", """            hypotheses = []  # final: (rotation, translation) for each solution x 5 symmetries
            for sol_R, sol_t in solutions:
                hypotheses += [
                    (sol_R, sol_t),
                    (sol_R @ rotZ_90.to(sol_R.dtype), sol_t),
                    (sol_R @ rotZ_180.to(sol_R.dtype), sol_t),
                    (sol_R @ rotZ_270.to(sol_R.dtype), sol_t),
                    (sol_R @ rotY_180.to(sol_R.dtype), sol_t),
                ]
""")
rep("""            best_rotation = rotation
""", """            best_rotation = rotation
            best_translation = translation
""")
rep("""            for rot_hyp in hypotheses:
                transformed_a_full = (rot_hyp @ keypoints_a_dev.T).T + translation
""", """            for rot_hyp, t_hyp in hypotheses:
                transformed_a_full = (rot_hyp @ keypoints_a_dev.T).T + t_hyp
""")
rep("""                    best_rotation = rot_hyp
                    best_linear_score = linear_score
""", """                    best_rotation = rot_hyp
                    best_translation = t_hyp
                    best_linear_score = linear_score
""")
rep("""            rotation = best_rotation
            feature_aware_score = best_linear_score
""", """            rotation = best_rotation
            translation = best_translation
            feature_aware_score = best_linear_score
""")

# 7. command-line options
rep("""    parser.add_argument(
        "--refiner",""", """    parser.add_argument("--ransac-topk", type=int, default=1,
                        help="final: RANSAC solutions to keep (official 1, final 3)")
    parser.add_argument("--ransac-min-deg", type=float, default=30.0,
                        help="final: min rotation difference (deg) between kept RANSAC solutions")
    parser.add_argument("--refinement-patience", type=int, default=30,
                        help="final: stop refinement after this many iterations without improvement (official 30, final 5)")
    parser.add_argument("--seed", type=int, default=None,
                        help="seed torch before each sample's RANSAC (reported runs: 0; official: unseeded)")
    parser.add_argument(
        "--refiner",""")
rep("""        icp_method=args.icp_method,
    )""", """        icp_method=args.icp_method,
        ransac_topk=args.ransac_topk,
        ransac_min_deg=args.ransac_min_deg,
        refinement_patience=args.refinement_patience,
        seed=args.seed,
    )""")

dst.write_text(s)
print(f"wrote {dst}")
