"""Distribution distances and analytical bridge evaluation metrics."""

import torch
from torch import Tensor


def sliced_w2_squared(
    a: Tensor,
    b: Tensor,
    seed: int = 98000,
    projections: int = 128,
) -> float:
    """Estimate squared sliced Wasserstein distance."""

    a = torch.as_tensor(a, dtype=torch.float32)
    b = torch.as_tensor(b, dtype=torch.float32, device=a.device)

    if a.ndim != 2 or a.shape != b.shape or len(a) == 0:
        raise ValueError("Expected equal nonempty sample shapes")

    if projections < 1:
        raise ValueError("Number of projections must be positive")

    if a.shape[1] == 1:
        return float(
            (
                a.sort(dim=0).values
                - b.sort(dim=0).values
            ).square().mean()
        )

    generator = torch.Generator(device=a.device).manual_seed(seed)

    directions = torch.randn(
        (a.shape[1], projections),
        generator=generator,
        dtype=a.dtype,
        device=a.device,
    )

    directions = directions / torch.linalg.vector_norm(
        directions, dim=0
    )

    projected_a = torch.sort(a @ directions, dim=0).values
    projected_b = torch.sort(b @ directions, dim=0).values

    return float((projected_a - projected_b).square().mean())


def energy_score(
    samples: Tensor,
    observations: Tensor,
) -> float:
    """Conditional U-statistic energy score."""

    samples = torch.as_tensor(samples, dtype=torch.float32)

    observations = torch.as_tensor(
        observations,
        dtype=samples.dtype,
        device=samples.device,
    )

    count = samples.shape[1]

    if count < 2:
        raise ValueError("At least two samples per query required")

    distance_to_observation = torch.linalg.vector_norm(
        samples - observations[:, None],
        dim=-1,
    ).mean(dim=1)

    pairwise_distance = torch.cdist(
        samples, samples
    ).sum(dim=(1, 2))

    dispersion = (
        0.5 * pairwise_distance / (count * (count - 1))
    )

    return float(
        (distance_to_observation - dispersion).mean()
    )


def gaussian_kl(
    samples: Tensor,
    reference_mean: Tensor,
    reference_covariance: Tensor,
) -> float:
    """KL from a fitted Gaussian to a reference Gaussian."""

    samples = torch.as_tensor(samples, dtype=torch.float64)

    if samples.ndim != 2 or len(samples) <= samples.shape[1]:
        raise ValueError("Insufficient samples for covariance estimation")

    mean = samples.mean(dim=0)
    centered = samples - mean

    covariance = centered.T @ centered / len(samples)

    reference_mean = torch.as_tensor(
        reference_mean,
        dtype=samples.dtype,
        device=samples.device,
    )

    reference_covariance = torch.as_tensor(
        reference_covariance,
        dtype=samples.dtype,
        device=samples.device,
    )

    predicted = torch.distributions.MultivariateNormal(
        loc=mean,
        covariance_matrix=covariance,
    )

    reference = torch.distributions.MultivariateNormal(
        loc=reference_mean,
        covariance_matrix=reference_covariance,
    )

    return float(
        torch.distributions.kl_divergence(
            predicted,
            reference,
        )
    )


def drift_mse(
    predicted: Tensor,
    reference: Tensor,
) -> float:
    """Mean squared error between predicted and reference drift."""

    if predicted.shape != reference.shape:
        raise ValueError("Drift shapes must match")

    return float(
        (predicted - reference).square().mean()
    )


def cross_covariance(
    x0: Tensor,
    x1: Tensor,
) -> Tensor:
    """Unbiased sample cross-covariance between paired endpoints."""

    if x0.ndim != 2 or x0.shape != x1.shape or len(x0) < 2:
        raise ValueError("Expected matching endpoint batches")

    centered0 = x0 - x0.mean(dim=0)
    centered1 = x1 - x1.mean(dim=0)

    return centered0.T @ centered1 / (len(x0) - 1)


def bias_variance(
    predictions: Tensor,
    reference: Tensor,
) -> dict[str, float]:
    """Bias-variance decomposition across independent training runs."""

    if predictions.shape[1:] != reference.shape:
        raise ValueError("Prediction and reference shapes must match")

    num_runs = predictions.shape[0]

    if num_runs < 2:
        raise ValueError("At least two independent runs required")

    mean_prediction = predictions.mean(dim=0)

    bias_squared = (
        mean_prediction - reference
    ).square().mean()

    variance = predictions.var(
        dim=0,
        unbiased=True,
    ).mean()

    mse = (
        predictions - reference
    ).square().mean()

    corrected_bias_squared = (
        bias_squared - variance / num_runs
    )

    return {
        "mse": float(mse),
        "bias_squared": float(bias_squared),
        "bias_squared_corrected": float(corrected_bias_squared),
        "variance": float(variance),
    }

def relative_mse(
    prediction: Tensor,
    target: Tensor,
) -> float:
    error = (prediction - target).square().mean()
    scale = target.square().mean().clamp_min(1e-12)

    return (error / scale).item()