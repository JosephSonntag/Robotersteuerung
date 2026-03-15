#!/usr/bin/env python3
"""
Compute a 2D rigid transform (rotation + translation, no scaling) from Lidar (x,y)
to Franka (x,y) using least-squares (Kabsch/Procrustes in 2D).

It also:
- prints the transform (R, t, yaw)
- validates via back-projection (predict Franka from Lidar)
- prints per-point errors, RMSE, max error
- is easy to extend with more point pairs

Units: meters.
"""

import math
import numpy as np


# every row: [x, y]
#LIDAR = np.array([
#    [0.52471,  0.11743],
#    [0.42415, -0.03696],
#    [0.36240, -0.02923],
#    [0.52868, -0.39493],
#    [0.63412, -0.05633],
#    [0.32373, 0.09728],
#], dtype=np.float64)

#FRANKA = np.array([
#    [-0.59173,  0.12395],
#    [-0.69360, -0.03483],
#    [-0.75456, -0.02662],
#    [-0.59868, -0.40124],
#    [-0.48756, -0.05443],
#    [-0.79435, 0.10320]
#], dtype=np.float64)


LIDAR = np.array([
    [0.434051357314289, -0.314389060807695],
    [0.190907651925992, 0.393446494802837],
    [0.540401789292956, -0.0176258578046757],
    [0.37673745457814, -0.0137820571095849],
    [0.426429734991757, 0.309813709066759],
    [0.555869849781663, 0.317949107115731],
], dtype=np.float64)

FRANKA = np.array([
    [-0.694,  -0.318],
    [-0.581, -0.315],
    [-0.588, -0.017],
    [-0.74, -0.012],
    [-0.695, 0.32],
    [-0.566, 0.323]
], dtype=np.float64)

def fit_rigid_2d(src_xy: np.ndarray, dst_xy: np.ndarray):
    """
    Find R (2x2) and t (2,) such that: dst ≈ R @ src + t
    R is a proper rotation (det(R)=+1), no scaling.

    Returns:
        R, t, yaw_rad, src_centroid, dst_centroid
    """
    assert src_xy.shape == dst_xy.shape
    assert src_xy.shape[1] == 2
    n = src_xy.shape[0]
    if n < 2:
        raise ValueError("Need at least 2 points for a 2D rigid fit (3+ is better).")

    src_c = src_xy.mean(axis=0)
    dst_c = dst_xy.mean(axis=0)

    X = src_xy - src_c
    Y = dst_xy - dst_c

    # 2D Kabsch: compute covariance and SVD
    H = X.T @ Y  # 2x2
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    # Enforce proper rotation (det=+1)
    if np.linalg.det(R) < 0:
        Vt[1, :] *= -1
        R = Vt.T @ U.T

    t = dst_c - (R @ src_c)
    yaw = math.atan2(R[1, 0], R[0, 0])  # rotation about +z (2D)
    return R, t, yaw, src_c, dst_c


def apply_transform(src_xy: np.ndarray, R: np.ndarray, t: np.ndarray):
    """dst = R @ src + t (for Nx2 points)."""
    return (src_xy @ R.T) + t  # (N,2)


def summarize_errors(pred: np.ndarray, gt: np.ndarray):
    """Compute per-point Euclidean error, RMSE, max, mean."""
    e = np.linalg.norm(pred - gt, axis=1)
    rmse = float(np.sqrt(np.mean(e**2)))
    mean = float(np.mean(e))
    mx = float(np.max(e)) if e.size else 0.0
    return e, rmse, mean, mx


def print_matrix(name, M):
    print(f"{name} =")
    with np.printoptions(precision=8, suppress=True):
        print(M)


def main():
    if LIDAR.shape != FRANKA.shape:
        raise ValueError(f"Shape mismatch: LIDAR {LIDAR.shape} vs FRANKA {FRANKA.shape}")

    n = LIDAR.shape[0]
    print(f"Using {n} point pairs.\n")

    R, t, yaw, src_c, dst_c = fit_rigid_2d(LIDAR, FRANKA)

    print_matrix("R (rotation)", R)
    print(f"t (translation) = [{t[0]:.8f}, {t[1]:.8f}]")
    print(f"yaw = {math.degrees(yaw):.6f} deg ({yaw:.8f} rad)")
    print(f"src centroid = [{src_c[0]:.6f}, {src_c[1]:.6f}]")
    print(f"dst centroid = [{dst_c[0]:.6f}, {dst_c[1]:.6f}]")

    # Back-projection validation
    pred = apply_transform(LIDAR, R, t)
    per_err, rmse, mean, mx = summarize_errors(pred, FRANKA)

    print("\nValidation (predict Franka from Lidar):")
    print("idx |   lidar_x   lidar_y  ->  pred_x    pred_y   |  gt_x     gt_y    |  err [m]")
    for i in range(n):
        lx, ly = LIDAR[i]
        px, py = pred[i]
        gx, gy = FRANKA[i]
        print(f"{i:3d} | {lx:+.5f}  {ly:+.5f}  ->  {px:+.5f}  {py:+.5f} | {gx:+.5f}  {gy:+.5f} | {per_err[i]:.5f}")

    print(f"\nRMSE = {rmse:.6f} m")
    print(f"Mean = {mean:.6f} m")
    print(f"Max  = {mx:.6f} m")

    print("\nExplicit mapping:")
    print(f"x_franka = {R[0,0]:.10f} * x_lidar + {R[0,1]:.10f} * y_lidar + {t[0]:+.10f}")
    print(f"y_franka = {R[1,0]:.10f} * x_lidar + {R[1,1]:.10f} * y_lidar + {t[1]:+.10f}")

    print("\nTF-friendly (2D planar) values:")
    print(f"translation: x={t[0]:.8f}, y={t[1]:.8f}, z=0")
    print(f"yaw (rad)={yaw:.8f}  (deg)={math.degrees(yaw):.6f}")

    # compute a “leave-one-out” style sanity check when more points
    if n >= 5:
        print("\nLeave-one-out check (fit on N-1, test on 1):")
        loo_errs = []
        for k in range(n):
            mask = np.ones(n, dtype=bool)
            mask[k] = False
            Rk, tk, _, _, _ = fit_rigid_2d(LIDAR[mask], FRANKA[mask])
            pk = apply_transform(LIDAR[k:k+1], Rk, tk)[0]
            ek = float(np.linalg.norm(pk - FRANKA[k]))
            loo_errs.append(ek)
            print(f"  left out idx {k}: err={ek:.6f} m")
        loo_errs = np.array(loo_errs, dtype=np.float64)
        print(f"  LOO mean={loo_errs.mean():.6f} m, max={loo_errs.max():.6f} m")
    else:
        print("\n(Leave-one-out check is enabled automatically for N>=5 points.)")


if __name__ == "__main__":
    main()