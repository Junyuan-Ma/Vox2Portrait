"""
================================
K-means clustering - PyTorch API
================================

The :meth:`pykeops.torch.LazyTensor.argmin` reduction supported by KeOps :class:`pykeops.torch.LazyTensor` allows us
to perform **bruteforce nearest neighbor search** with four lines of code.
It can thus be used to implement a **large-scale**
`K-means clustering <https://en.wikipedia.org/wiki/K-means_clustering>`_,
**without memory overflows**.

.. note::
  For large and high dimensional datasets, this script
  **outperforms its NumPy counterpart**
  as it avoids transfers between CPU (host) and GPU (device) memories.


"""

########################################################################
# Setup
# -----------------
# Standard imports:

import time
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
try:
    from matplotlib import pyplot as plt
except ImportError:  # pragma: no cover - optional plotting helper
    plt = None
try:
    from pykeops.torch import LazyTensor
except ImportError:  # pragma: no cover - optional acceleration helper
    LazyTensor = None
try:
    from IPython import embed
except ImportError:  # pragma: no cover - optional debugging helper
    embed = None


def run_kmeans(x, num_cluster_list, Niter, temperature, verbose=True, metric="cosine"):
    """Run independent clustering problems at multiple granularities.

    CMPC compares normalized embeddings with cosine similarity, so spherical
    K-means is the default. Euclidean K-means remains available for ablations.
    """
    if metric not in ("cosine", "euclidean"):
        raise ValueError("Unsupported clustering metric '{}'. Use cosine or euclidean.".format(metric))
    if x.ndim != 2:
        raise ValueError("Expected a 2D feature matrix, got shape {}".format(tuple(x.shape)))

    x = x.detach()
    if metric == "cosine":
        x = F.normalize(x, p=2, dim=1)

    results = {'inst2cluster': [], 'centroids': [], 'Dist': [], 'density': []}
    eps = 1e-6

    for K in num_cluster_list:
        K = int(K)
        if K <= 0 or K > x.shape[0]:
            raise ValueError("Invalid cluster count K={} for {} feature vectors".format(K, x.shape[0]))

        if metric == "cosine":
            cl, centroids, Dist = KMeans_cosine(x, K, Niter, verbose)
        else:
            cl, centroids, Dist = KMeans(x, K, Niter, verbose)

        # Prototype logits use cosine similarity in InstProtoCLR.
        centroids = F.normalize(centroids.to(x.device), p=2, dim=1)

        # sample-to-centroid distances for each cluster
        cluster_ids = cl.detach().cpu().tolist()
        distances = Dist.detach().reshape(-1).cpu().tolist()
        Dcluster = [[] for c in range(K)]
        for im, cluster_id in enumerate(cluster_ids):
            Dcluster[cluster_id].append(max(float(distances[im]), 0.0))

        # print('Dcluster', len(Dcluster), len(Dcluster[0]), Dcluster[0][0])  # k, points_per_cluster, dist

        # concentration estimation (phi)
        density = np.zeros(K)
        for i, dist in enumerate(Dcluster):
            if len(dist) > 1:
                d = np.sqrt(np.asarray(dist, dtype=np.float64)).mean() / np.log(len(dist) + 10)
                density[i] = d

        # if cluster only has one point, use the max to estimate its concentration
        positive_density = density[density > eps]
        dmax = positive_density.max() if positive_density.size else 1.0
        if not np.isfinite(dmax) or dmax <= 0:
            dmax = 1.0
        for i, dist in enumerate(Dcluster):
            if len(dist) <= 1:
                density[i] = dmax

        density = np.nan_to_num(density, nan=dmax, posinf=dmax, neginf=dmax)
        lo = np.percentile(density, 10)
        hi = np.percentile(density, 90)
        if not np.isfinite(lo):
            lo = eps
        if not np.isfinite(hi) or hi < lo:
            hi = max(lo, 1.0)
        density = density.clip(lo, hi)  # clamp extreme values for stability
        mean_density = density.mean()
        if (not np.isfinite(mean_density)) or mean_density <= eps:
            mean_density = 1.0
        density = temperature * density / mean_density  # scale the mean to temperature
        density = np.nan_to_num(density, nan=temperature, posinf=temperature, neginf=temperature)
        density = np.maximum(density, eps)

        density = torch.as_tensor(density, dtype=x.dtype, device=x.device)

        results['inst2cluster'].append(cl)
        results['centroids'].append(centroids)
        results['Dist'].append(torch.as_tensor(distances, dtype=x.dtype))
        results['density'].append(density)

    return results


########################################################################
# Simple implementation of the K-means algorithm:


def KMeans(x, K=10, Niter=10, verbose=True):
    """Implements Lloyd's algorithm for the Euclidean metric."""
    if LazyTensor is None:
        return KMeans_torch(x, K=K, Niter=Niter, verbose=verbose)

    start = time.time()
    N, D = x.shape  # Number of samples, dimension of the ambient space

    centroids = x[:K, :].clone()  # Simplistic initialization for the centroids

    x_i = LazyTensor(x.view(N, 1, D))  # (N, 1, D) samples
    c_j = LazyTensor(centroids.view(1, K, D))  # (1, K, D) centroids

    # K-means loop:
    # - x  is the (N, D) point cloud,
    # - cl is the (N,) vector of class labels
    # - c  is the (K, D) cloud of cluster centroids
    for i in range(Niter):
        # E step: assign points to the closest cluster -------------------------
        D_ij = ((x_i - c_j) ** 2).sum(-1)  # (N, K) symbolic squared distances
        cl = D_ij.argmin(dim=1).long().view(-1)  # Points -> Nearest cluster
        Dist = D_ij.min(dim=1)

        # M step: update the centroids to the normalized cluster average: ------
        # Compute the sum of points per cluster:
        centroids.zero_()
        centroids.scatter_add_(0, cl[:, None].repeat(1, D), x)

        # Divide by the number of points per cluster:
        Ncl = torch.bincount(cl, minlength=K).type_as(centroids).view(K, 1)
        empty = Ncl.squeeze(1) == 0
        centroids /= Ncl.clamp_min(1.0)  # in-place division to compute the average
        if empty.any():
            replacement_ids = torch.randperm(N, device=x.device)[: int(empty.sum().item())]
            centroids[empty] = x[replacement_ids]

    if verbose:  # Fancy display -----------------------------------------------
        torch.cuda.synchronize()
        end = time.time()
        print(f"K-means for the Euclidean metric with {N:,} points in dimension {D:,}, K = {K:,}:")
        print(
            "Timing for {} iterations: {:.5f}s = {} x {:.5f}s\n".format(
                Niter, end - start, Niter, (end - start) / Niter
            )
        )

    return cl, centroids, Dist


def KMeans_torch(x, K=10, Niter=10, verbose=True, chunk_size=1024):
    """Chunked Lloyd's algorithm without pykeops."""

    start = time.time()
    N, D = x.shape
    centroids = x[:K, :].clone()
    last_dist = None

    for _ in range(Niter):
        assignments = []
        distances = []

        for start_idx in range(0, N, chunk_size):
            chunk = x[start_idx : start_idx + chunk_size]
            dist = torch.cdist(chunk, centroids, p=2) ** 2
            min_dist, cl = dist.min(dim=1)
            assignments.append(cl)
            distances.append(min_dist.unsqueeze(1))

        cl = torch.cat(assignments, dim=0)
        Dist = torch.cat(distances, dim=0)
        last_dist = Dist

        centroids.zero_()
        centroids.scatter_add_(0, cl[:, None].repeat(1, D), x)

        Ncl = torch.bincount(cl, minlength=K).type_as(centroids).view(K, 1)
        empty = Ncl.squeeze(1) == 0
        Ncl = Ncl.clamp_min(1.0)
        centroids /= Ncl
        if empty.any():
            centroids[empty] = x[torch.randperm(N, device=x.device)[: empty.sum()]]

    if verbose:
        if x.is_cuda:
            torch.cuda.synchronize()
        end = time.time()
        print(f"K-means (torch fallback) with {N:,} points in dimension {D:,}, K = {K:,}:")
        print(
            "Timing for {} iterations: {:.5f}s = {} x {:.5f}s\n".format(
                Niter, end - start, Niter, (end - start) / Niter
            )
        )

    return cl, centroids, last_dist


def KMeans_cosine(x, K=10, Niter=10, verbose=True):
    """Implements Lloyd's algorithm for the Cosine similarity metric."""
    if LazyTensor is None:
        return KMeans_cosine_torch(x, K=K, Niter=Niter, verbose=verbose)

    start = time.time()
    N, D = x.shape  # Number of samples, dimension of the ambient space
    if K <= 0 or K > N:
        raise ValueError("K must be in [1, N], got K={} and N={}".format(K, N))

    x = F.normalize(x, dim=1, p=2)
    c = x[:K, :].clone()  # Deterministic initialization, matching the original code.

    x_i = LazyTensor(x.view(N, 1, D))  # (N, 1, D) samples
    c_j = LazyTensor(c.view(1, K, D))  # (1, K, D) centroids

    # K-means loop:
    # - x  is the (N, D) point cloud,
    # - cl is the (N,) vector of class labels
    # - c  is the (K, D) cloud of cluster centroids
    for i in range(Niter):
        # E step: assign points to the closest cluster -------------------------
        S_ij = x_i | c_j  # (N, K) symbolic Gram matrix of dot products
        cl = S_ij.argmax(dim=1).long().view(-1)  # Points -> Nearest cluster

        # M step: update spherical centroids with normalized cluster averages.
        c.zero_()
        c.scatter_add_(0, cl[:, None].repeat(1, D), x)

        counts = torch.bincount(cl, minlength=K)
        empty = counts == 0
        c /= counts.clamp_min(1).to(dtype=c.dtype).view(K, 1)
        if empty.any():
            replacement_ids = torch.randperm(N, device=x.device)[: int(empty.sum().item())]
            c[empty] = x[replacement_ids]
        c[:] = F.normalize(c, dim=1, p=2)

    # Recompute assignments and distances against the final centers.
    x_i = LazyTensor(x.view(N, 1, D))
    c_j = LazyTensor(c.view(1, K, D))
    S_ij = x_i | c_j
    # KeOps LazyTensor.max() returns only the reduced values, unlike
    # torch.Tensor.max(dim=...), which returns (values, indices).
    max_similarity = S_ij.max(dim=1)
    cl = S_ij.argmax(dim=1).long().view(-1)
    Dist = (1.0 - max_similarity).clamp_min(0.0).view(-1, 1)

    if verbose:  # Fancy display -----------------------------------------------
        torch.cuda.synchronize()
        end = time.time()
        print(f"K-means for the cosine similarity with {N:,} points in dimension {D:,}, K = {K:,}:")
        print(
            "Timing for {} iterations: {:.5f}s = {} x {:.5f}s\n".format(
                Niter, end - start, Niter, (end - start) / Niter
            )
        )

    return cl, c, Dist


def KMeans_cosine_torch(x, K=10, Niter=10, verbose=True, chunk_size=1024):
    start = time.time()
    N, D = x.shape
    if K <= 0 or K > N:
        raise ValueError("K must be in [1, N], got K={} and N={}".format(K, N))

    x = F.normalize(x, dim=1, p=2)
    c = x[:K, :].clone()

    for _ in range(Niter):
        assignments = []
        for start_idx in range(0, N, chunk_size):
            chunk = x[start_idx : start_idx + chunk_size]
            sim = chunk @ c.t()
            cl = sim.argmax(dim=1)
            assignments.append(cl)
        cl = torch.cat(assignments, dim=0)

        c.zero_()
        c.scatter_add_(0, cl[:, None].repeat(1, D), x)
        counts = torch.bincount(cl, minlength=K)
        empty = counts == 0
        c /= counts.clamp_min(1).to(dtype=c.dtype).view(K, 1)
        if empty.any():
            c[empty] = x[torch.randperm(N, device=x.device)[: int(empty.sum().item())]]
        c[:] = F.normalize(c, dim=1, p=2)

    # Return final assignments and cosine distances, matching the KeOps path.
    similarities = []
    for start_idx in range(0, N, chunk_size):
        similarities.append(x[start_idx : start_idx + chunk_size] @ c.t())
    max_similarity, cl = torch.cat(similarities, dim=0).max(dim=1)
    Dist = (1.0 - max_similarity).clamp_min(0.0).view(-1, 1)

    if verbose:
        if x.is_cuda:
            torch.cuda.synchronize()
        end = time.time()
        print(f"K-means cosine (torch fallback) with {N:,} points in dimension {D:,}, K = {K:,}:")
        print(
            "Timing for {} iterations: {:.5f}s = {} x {:.5f}s\n".format(
                Niter, end - start, Niter, (end - start) / Niter
            )
        )

    return cl, c, Dist
