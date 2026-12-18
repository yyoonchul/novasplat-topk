"""Final setting H2-k3-p5, change 1: keep up to K distinct RANSAC solutions instead of one.

The official NovaSplat coarse stage keeps only the max-inlier RANSAC solution and scores its 5 box-symmetry
hypotheses with the feature score. topk_solutions() keeps that official solution first and adds up to K-1 more
solutions whose rotation differs from every kept one by more than min_deg, ranked by inlier count and refit on
their inliers. Every solution then gets the same 5 symmetry hypotheses, each scored with its own translation.

Same code as src/experiments/harness/ns_variants.py (ransac_extra, _kabsch, rot_angle_deg), which produced the
reported results; only the experiment logging was removed. With k=1 the official solution is returned unchanged.
"""
import torch


def rot_angle_deg(A, B):
    c = (torch.trace(A.T @ B) - 1) / 2
    return float(torch.rad2deg(torch.arccos(torch.clamp(c, -1.0, 1.0))))


def _kabsch(p1, p2):
    """p1, p2: (B, n, 3) -> R (B,3,3), t (B,3) with p2 ~ R p1 + t (same as the official batched Kabsch)."""
    c1, c2 = p1.mean(dim=1, keepdim=True), p2.mean(dim=1, keepdim=True)
    H = (p1 - c1).transpose(1, 2) @ (p2 - c2)
    U, _, Vt = torch.linalg.svd(H)
    R = Vt.transpose(1, 2) @ U.transpose(1, 2)
    neg = torch.det(R) < 0
    if neg.any():
        Vt = Vt.clone()
        Vt[neg, 2, :] *= -1
        R[neg] = Vt[neg].transpose(1, 2) @ U[neg].transpose(1, 2)
    t = c2.squeeze(1) - (R @ c1.squeeze(1).unsqueeze(-1)).squeeze(-1)
    return R, t


def topk_solutions(keypoints_a, keypoints_b, idx_1, idx_2, rotation, translation, k=1, min_deg=30.0):
    """Return [(R, t)]: the official solution first, then up to k-1 more distinct RANSAC solutions."""
    sols = [(rotation, translation)]
    if k <= 1 or idx_1.numel() < 3:
        return sols
    from novasplat.utils.pose_estimation import estimate_inlier_threshold, sample_pruned_triplets
    dev = rotation.device
    c1 = keypoints_a.to(dev)[idx_1.to(dev)].float()
    c2 = keypoints_b.to(dev)[idx_2.to(dev)].float()
    thr = estimate_inlier_threshold(c1, c2, None)
    p1, p2 = sample_pruned_triplets(corr_pts1=c1, corr_pts2=c2, num_iterations=10000, edge_tol=0.1, device=dev)
    R, t = _kabsch(p1, p2)
    scores = []
    for s in range(0, R.shape[0], 1024):
        tr = torch.einsum("kij,mj->kmi", R[s:s + 1024], c1) + t[s:s + 1024].unsqueeze(1)
        scores.append((torch.norm(tr - c2.unsqueeze(0), dim=2) < thr).sum(dim=1))
    scores = torch.cat(scores)
    kept = [rotation.float()]
    for i in torch.argsort(scores, descending=True)[:4000].tolist():
        if min(rot_angle_deg(R[i], kk) for kk in kept) <= min_deg:
            continue
        inl = torch.norm((R[i] @ c1.T).T + t[i] - c2, dim=1) < thr
        Ri, ti = (R[i], t[i])
        if int(inl.sum()) >= 3:
            Rr, tr_ = _kabsch(c1[inl][None], c2[inl][None])
            Ri, ti = Rr[0], tr_[0]
        if min(rot_angle_deg(Ri, kk) for kk in kept) <= min_deg:
            continue
        kept.append(Ri)
        sols.append((Ri.to(rotation.dtype), ti.to(translation.dtype)))
        if len(sols) >= k:
            break
    return sols
