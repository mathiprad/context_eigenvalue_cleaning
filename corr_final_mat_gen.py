import numpy as np


def gen_normal_matrix(
    n: int, p: int, mean: float = 0.0, std_dev: float = 1.0
) -> np.ndarray:
    """
    generates a n*p array of univariate normal random numbers
    """
    return np.random.normal(loc=mean, scale=std_dev, size=(n, p))


def gen_invwishart_matrix(n: int, p: int) -> np.ndarray:
    """
    generates an inverse-Wishart distributed matrix of size p*p with n degrees of freedom
    """
    Y = gen_normal_matrix(n, p)
    X = Y.T @ Y
    X = np.linalg.inv(X)

    return X


def generate_block_sigma(
    block_sizes: list[int], within_rhos: list[float]
) -> np.ndarray:
    """
    generates a block-diagonal covariance matrix with constant within-block correlations
    and size (sum block_sizes)*(sum block_sizes)
    """
    blocks = []
    for m, rho in zip(block_sizes, within_rhos):
        # build each block with constant correlation rho
        B = (1.0 - rho) * np.eye(m) + rho * np.ones((m, m))
        blocks.append(B)

    # build the full covariance matrix placing the blocks on the diagonal
    p = sum(block_sizes)
    sigma = np.zeros((p, p))
    start_i = 0
    for m, B in zip(block_sizes, blocks):
        sigma[start_i : start_i + m, start_i : start_i + m] = B
        start_i += m

    return sigma


def mat_sqrt(A: np.ndarray) -> np.ndarray:
    """
    computes the square root of a symmetric positive definite matrix A
    """
    eigvals, eigvecs = np.linalg.eigh(A)

    return eigvecs @ np.diag(np.sqrt(eigvals)) @ eigvecs.T


def generate_structured_invwishart(
    n: int, block_sizes: list[int], within_rhos: list[float]
) -> np.ndarray:
    """
    generates a structured inverse-Wishart distributed matrix with block structure
    defined by block_sizes and within-block correlations defined by within_rhos
    """
    p = sum(block_sizes)

    # generate the structure component
    sigma_block = generate_block_sigma(block_sizes, within_rhos)
    identity_block = np.eye(p)
    P = np.concatenate([sigma_block, identity_block], axis=1)
    S = P @ P.T
    S_sqrt = mat_sqrt(S)

    # generate the inverse-Wishart component
    C_0 = gen_invwishart_matrix(n, p)

    # combine the two components to get structured inverse-Wishart
    C = S_sqrt @ C_0 @ S_sqrt

    return C
