import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, random_split
from torch.utils.data._utils.collate import default_collate

import numpy as np
import cupy as cp

import os
import json
from tqdm import tqdm

from corr_final_mat_gen import generate_structured_invwishart


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


definition_np = np.float32
definition_torch = torch.float32


# SYNTHETIC DATASET GENERATION


def generate_multivariate_normal_from_cholesky(
    mean: cp.ndarray, L: cp.ndarray, t: int
) -> cp.ndarray:
    """generates t samples from a multivariate normal distribution with given mean and Cholesky decomposition of covariance"""
    Z = cp.random.randn(t, len(mean), dtype=np.float32)
    return mean + Z @ L.T


def cholesky_decomposition(cov: cp.ndarray) -> cp.ndarray:
    """computes the Cholesky decomposition of a covariance matrix"""
    cov = cp.asarray(cov, dtype=definition_np)
    return cp.linalg.cholesky(cov)


def collate_batch_multi_p(
    item_list: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """custom collate function for DataLoader that supports variable-sized covariance matrices"""
    grouped_item = {}
    for item in item_list:
        size = item[0].shape[0]
        grouped_item[size] = grouped_item.get(size, []) + [item]

    batch = []
    for size in grouped_item.keys():
        batch.append(default_collate(grouped_item[size]))
    return batch


class CovDataset(Dataset):
    def __init__(
        self,
        t_list: list[float],
        C_matrix: list[cp.ndarray],
    ) -> None:
        self.t_list = t_list
        self.C_matrix = C_matrix

    def __len__(self) -> int:
        return int(len(self.C_matrix) * 4)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # start randomly selecting one ratio among t_list
        size_ratio = np.random.choice(self.t_list)
        # then randomly select one covariance matrix among C_matrix
        n = np.random.randint(len(self.C_matrix))
        C_structured = self.C_matrix[n]

        # we compute the useful parameters to generate the stocks returns synthetic datas
        p = C_structured.shape[0]
        t = int(p / size_ratio)
        L = cholesky_decomposition(C_structured)

        # we generate the stocks returns synthetic datas (shape: t * p)
        Y = generate_multivariate_normal_from_cholesky(
            cp.zeros(p, dtype=definition_np), L, t
        )

        # we compute the empirical covariance matrix from the generated data (shape: p * p)
        sigma_hat = cp.cov(Y, rowvar=False, dtype=definition_np)

        # we compute eigenvalues/eigenvectors of the empirical covariance matrix
        eigvals, eigvecs = cp.linalg.eigh(sigma_hat)

        # we orient the eigenvectors so that the sum of their coordinates
        # is positive as discussed in our paper
        signs = cp.sign(cp.sum(eigvecs, axis=0))
        signs[signs == 0] = 1
        eigvecs = eigvecs * signs

        # FEATURE EXTRACTION
        # 1 - eigenvalues
        f1 = eigvals.reshape(p, 1)

        # 2 - size ratio p/t
        f2 = cp.ones((p, 1), dtype=definition_np) * size_ratio

        # 3 - time ratio t (optional, not in the paper)
        f3 = cp.ones((p, 1), dtype=definition_np) * t

        # embedding vector
        X_np = cp.concatenate([f1, f2, f3], axis=1, dtype=definition_np)

        # convert to torch tensors
        X = torch.tensor(X_np, dtype=torch.float32, device=device)
        y = torch.tensor(C_structured, dtype=torch.float32, device=device)
        P = torch.tensor(eigvecs, dtype=torch.float32, device=device)

        return X, y, P

    def make_loaders(
        self, val_ratio: float = 0.2, batch_size: int = 8
    ) -> tuple[DataLoader, DataLoader]:
        """generates two loaders from the dataset for training and validation according to val_ratio"""
        # compute the number of samples for training and validation
        N = len(self.C_matrix)
        Nv = int(N * val_ratio)
        Nt = N - Nv

        # we randomly split the covariance matrices
        permutation = torch.randperm(N).tolist()
        train_idx, val_idx = permutation[:Nt], permutation[Nt:]
        train_covs = [self.C_matrix[i] for i in train_idx]
        val_covs = [self.C_matrix[i] for i in val_idx]

        # we generate the two datasets train/val
        train_dataset = CovDataset(t_list=self.t_list, C_matrix=train_covs)
        test_dataset = CovDataset(t_list=self.t_list, C_matrix=val_covs)

        # we create the two dataloaders with the custom collate function to
        # support variable-sized covariance matrices
        return (
            DataLoader(
                train_dataset,
                batch_size=batch_size,
                num_workers=0,
                pin_memory=False,
                collate_fn=collate_batch_multi_p,
            ),
            DataLoader(
                test_dataset,
                batch_size=batch_size,
                num_workers=0,
                pin_memory=False,
                collate_fn=collate_batch_multi_p,
            ),
        )


def gen_new_C() -> list[cp.ndarray]:
    """generates new list of covariance matrices with different parameters"""
    C_matrix = []

    # we loop over the different parameters and generate MATRIX_PER_PARAMS covariance
    # matrices for each of them, using the structured inverse Wishart distribution
    for p, df in C_PARAMS_VALUES:
        for _ in range(MATRIX_PER_PARAMS):
            n_blocks = np.random.randint(MIN_BLOCKS, MAX_BLOCKS + 1)
            block_sizes = np.ones(n_blocks, dtype="int")
            block_sizes += np.random.multinomial(
                int(p - n_blocks), np.ones(n_blocks) / n_blocks
            )
            within_rhos = np.random.uniform(
                MIN_CORRELATION, MAX_CORRELATION, size=n_blocks
            ).tolist()
            C_structured = generate_structured_invwishart(df, block_sizes, within_rhos)

            std = cp.sqrt(cp.diag(C_structured))

            std_outer = cp.outer(std, std)

            corr = cp.array(C_structured) / std_outer

            C_matrix.append(corr)

    return C_matrix


# MODEL DEFINITION


class EigenvectorDeepSetEmbedding(nn.Module):
    """the model that computes the eigenvector embedding from the input features and the eigenvectors"""

    def __init__(self, hidden_dim: int, embedding_dim: int) -> None:
        super().__init__()

        # the three layers described in the slides of the presentation
        # the only difference is that we inputed the shape ratios also
        # in this embedding model
        self.phi = nn.Linear(3, hidden_dim)
        self.psi = nn.Linear(2 * hidden_dim, hidden_dim)
        self.rho = nn.Linear(hidden_dim, embedding_dim)

    def forward(self, X: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
        """
        eigenvector embedding procedure described in the slides and report
        respecting all the architecture hypotheses
        """
        P_u = P.unsqueeze(-1)  # (batch, p, p, 1)
        ratio = X[:, :, 1].unsqueeze(-1).unsqueeze(-1)  # (batch, p, 1, 1)
        t = X[:, :, 2].unsqueeze(-1).unsqueeze(-1)  # (batch, p, 1, 1)

        P_u = torch.cat(
            [P_u, t.expand_as(P_u), ratio.expand_as(P_u)], dim=-1
        )  # (batch, p, p, 3)

        # we pass the two shape features concatenated to each value of the eigenvectors to the embedding model
        H = self.phi(P_u)  # (batch, p, p, hidden_dim)

        # we compute the mean over the p values of each eigenvector
        H_mean = H.mean(dim=-2, keepdim=True)  # (batch, p, 1, hidden_dim)

        # we concatenate each value embedding with the mean embedding to make them interract through psi
        H_cat = torch.cat(
            [H, H_mean.expand_as(H)], dim=-1
        )  # (batch, p, p, 2 * hidden_dim)
        H2 = self.psi(H_cat)  # (batch, p, p, hidden_dim)

        # we sum over the p values of each eigenvector
        S = H2.sum(dim=-2)  # (batch,p, hidden_dim)

        # we pass it trough rho to get the final embedding of each eigenvector
        embedding = self.rho(S)  # (batch, p , embedding_dim)

        return embedding


class DeepSetsEigenContext(nn.Module):
    """
    optional layer that takes the eigenvector embeddings and makes them interract to gain more contextual information
    it replicates the mechanism of the previous embedding, making each embedding interract with the mean of the embeddings
    this layer is not described in the report and can be removed but improves the results
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_phi: int = 512,
        hidden_rho: int = 256,
    ) -> None:
        super().__init__()

        # first linear layer
        self.phi = nn.Sequential(
            nn.Linear(input_dim, hidden_phi),
            nn.ReLU(),
            nn.Linear(hidden_phi, hidden_phi),
            nn.ReLU(),
        )
        # output layer that takes the concatenation embedding + mean_embedding
        self.rho = nn.Sequential(
            nn.Linear(2 * hidden_phi, hidden_rho),
            nn.ReLU(),
            nn.Linear(hidden_rho, hidden_rho),
            nn.ReLU(),
            nn.Linear(hidden_rho, output_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # apply first layer
        h_i = self.phi(x)  # (batch, p, hidden_phi)

        # mean over the outputs
        h_global = h_i.mean(dim=1, keepdim=True)  # (batch, 1, hidden_phi)
        h_global = h_global.expand(-1, h_i.size(1), -1)  # (batch, p, hidden_phi)

        # concatenate projected embedding + mean
        h_cat = torch.cat([h_i, h_global], dim=-1)  # (batch, p, 2*hidden_phi)

        # final layer projeciton
        out = self.rho(h_cat)  # (batch, p, 1)

        return out  # (batch, p, output_dim)


class DeepSetsEigenModel(nn.Module):
    """
    baseline model used to predict the eigenvalues shrinkage (= clean the eigenvalues)
    uses again the same DeepSet principle making each input interract with the mean

    baseline usage: input only the eigenvalues + shape ratios, no eigenvector embedding
    full model usage: input the eigenvalues + shape ratios + eigenvector embeddings
    """

    def __init__(
        self, input_dim: int, hidden_phi: int = 64, hidden_rho: int = 64
    ) -> None:
        super().__init__()
        # first layer
        self.phi = nn.Sequential(
            nn.Linear(input_dim, hidden_phi),
            nn.ReLU(),
            nn.Linear(hidden_phi, hidden_phi),
            nn.ReLU(),
        )
        # output layer that takes the concatenation value + mean_value
        self.rho = nn.Sequential(
            nn.Linear(2 * hidden_phi, hidden_rho),
            nn.ReLU(),
            nn.Linear(hidden_rho, 1),
        )
        self.validation_loss = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # apply first layer
        h_i = self.phi(x)  # (batch, p, hidden_phi)

        # mean over the outputs
        h_global = h_i.mean(dim=1, keepdim=True)  # (batch, 1, hidden_phi)
        h_global = h_global.expand(-1, h_i.size(1), -1)  # (batch, p, hidden_phi)

        # concatenate projected value + mean
        h_cat = torch.cat([h_i, h_global], dim=-1)  # (batch, p, 2*hidden_phi)

        # final layer projeciton
        out = self.rho(h_cat)  # (batch, p, 1)
        return out.squeeze(-1)  # (batch, p)


class FullDeepSetModel(nn.Module):
    """
    the full model that:
    - embeds each eigenvector with the eigenvector embedding model
    - makes the eigenvector embeddings interract with each other
    - takes the eigenvector embeddings + eigenvalues + shape ratios as input to the baseline model
    """

    def __init__(self, context_dim: int, vector_embeding_dim: int) -> None:
        super().__init__()
        # eigenvector embedding layer
        self.eigenvector_embedding = EigenvectorDeepSetEmbedding(
            256, vector_embeding_dim
        )

        # optional layer to make the eigenvector embedding interact with each other
        self.context_model = DeepSetsEigenContext(
            input_dim=vector_embeding_dim, output_dim=context_dim
        )

        # final layer that takes eigenvector embedding + eigenvalues + shape ratios this layer
        # is the baseline model fed with the baseiline parameters plus eigenvectors embeddings
        self.baseline_eigen_model = DeepSetsEigenModel(input_dim=3 + context_dim)

        self.validation_loss = []

    def forward(self, X: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
        # compute the eigenvector embedding
        vector_embedding = self.eigenvector_embedding(
            X, P.transpose(-1, -2)
        )
        
        # optional interactions between the eigenvector embeddings
        contexts = self.context_model(vector_embedding)
        
        # final eigenvalue prediction again adding shape ratios and eigenvalues
        pred = self.baseline_eigen_model(
            torch.cat((X, contexts), dim=-1)
        )
        return pred


# LOSS FUNCTION DEFINITION


class loss_function(nn.Module):
    """
    the loss function used is the Frobenius norm between the predicted covariance matrix
    and the true covariance matrix normalized by the Frobenius norm of the true covariance matrix,
    as described in our report
    """

    def __init__(self):
        super().__init__()

    def forward(self, y_pred, y_true):
        # computation of the loss over one batch
        return torch.mean(
            torch.norm(y_pred - y_true, dim=(1, 2)) ** 2
            / torch.norm(y_true, dim=(1, 2)) ** 2
        )


# GLOBAL DATASET AND MODELS INSTANTIATION


def gen_new_dataset_models() -> tuple[
    DataLoader, DataLoader, FullDeepSetModel, DeepSetsEigenModel
]:
    """instantiates new dataset and baseline/full models for a new training"""
    # generation of covariance matrices
    C_matrix = gen_new_C()

    # dataset instantiation
    dataset = CovDataset(t_list=[0.2], C_matrix=C_matrix)

    # train/val split and dataloaders instantiation
    train_loader, val_loader = dataset.make_loaders(
        val_ratio=0.2, batch_size=BATCH_SIZE
    )

    # baseline and full model instantiation
    baseline_model = DeepSetsEigenModel(input_dim=3).to(device)
    full_model = FullDeepSetModel(context_dim=CONTEXT_DIM, vector_embeding_dim=200).to(
        device
    )

    return train_loader, val_loader, full_model, baseline_model


# TESTING AND TRAINING FUNCTIONS


def test_model(
    val_loader: DataLoader,
    model: FullDeepSetModel | DeepSetsEigenModel,
    n_batch: int,
    context_model: bool = False,
    leaky_model: bool = False,
) -> tuple[float, float]:
    """computes the validation loss of a model by averaging the loss over n_batch batches"""
    losses = []

    for _ in range(n_batch):
        loss_fn = loss_function()

        val_loss = 0

        for batch in val_loader:
            for Xb, yb, Pb in batch:
                # pass the batch trough the model and compute the loss
                Xb = Xb.to(device)
                yb = yb.to(device)
                Pb = Pb.to(device)

                if leaky_model:
                    pred = model(Xb,Pb,yb)
                elif context_model:
                    pred = model(Xb, Pb)
                else:
                    pred = model(Xb)

                emp_cov = (
                    Pb @ torch.diag_embed(pred) @ Pb.transpose(-1, -2)
                )  # (batch, p, p)

                loss = loss_fn(emp_cov, yb).type(torch.float32)
                val_loss += loss.item() * Xb.size(0)

        val_loss /= len(val_loader.dataset)
        losses.append(val_loss)

    return np.mean(losses), np.std(losses)


def train_model(
    full_model: FullDeepSetModel,
    baseline_model: DeepSetsEigenModel,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int,
    lr: float,
) -> None:
    """
    training function that trains both the full model and the baseline model over the
    same training batches, and saves the validation loss at each epoch for both of them
    """
    opt_full = torch.optim.Adam(full_model.parameters(), lr=lr)
    opt_baseline = torch.optim.Adam(baseline_model.parameters(), lr=lr)

    loss_fn = loss_function()

    for epoch in tqdm(range(epochs)):
        # TRAIN BOTH MODELS
        full_model.train()
        baseline_model.train()

        train_loss_full = 0
        train_loss_baseline = 0
        for batch in train_loader:
            opt_full.zero_grad()
            opt_baseline.zero_grad()
            for Xb, yb, Pb in batch:
                Xb = Xb.to(device).float()
                yb = yb.to(device).float()
                Pb = Pb.to(device).float()

                # TRAIN FULL MODEL

                pred_full = full_model(Xb, Pb)
                emp_cov_full = Pb @ torch.diag_embed(pred_full) @ Pb.transpose(-1, -2)

                loss_full = loss_fn(emp_cov_full, yb)
                loss_full.backward()

                # TRAIN BASELINE MODEL

                pred_baseline = baseline_model(Xb)
                emp_cov_baseline = (
                    Pb @ torch.diag_embed(pred_baseline) @ Pb.transpose(-1, -2)
                )

                loss_baseline = loss_fn(emp_cov_baseline, yb)
                loss_baseline.backward()

                train_loss_full += loss_full.item() * Xb.size(0)
                train_loss_baseline += loss_baseline.item() * Xb.size(0)

            opt_full.step()
            opt_baseline.step()

        train_loss_full /= len(train_loader.dataset)
        train_loss_baseline /= len(train_loader.dataset)

        # VALIDATION OF BOTH MODELS
        full_model.eval()
        baseline_model.eval()

        with torch.no_grad():
            val_loss_full = test_model(
                val_loader, full_model, n_batch=1, context_model=True
            )[0]
            val_loss_baseline = test_model(
                val_loader, baseline_model, n_batch=1
            )[0]

        full_model.validation_loss.append(val_loss_full)
        baseline_model.validation_loss.append(val_loss_baseline)


def empirical_model(batch_features: torch.Tensor) -> torch.Tensor:
    """
    we define a simple empirical model that takes the eigenvalues as input and outputs them without any
    modification, this model is used as a baseline to compare our models with the empirical eigenvalues
    """
    eigenvalues = batch_features[:, :, 0]
    return eigenvalues


def ideal_model(
    batch_features: torch.Tensor, Pb: torch.Tensor, yb: torch.Tensor
) -> torch.Tensor:
    """
    we define an ideal model that takes the eigenvalues as input and outputs the ideal eigenvalues that would
    minimize the loss function, this model is used to see how close we are to optimal solutions
    """
    pred = Pb.transpose(-1, -2) @ yb @ Pb
    ideal_eigenvalues = torch.diagonal(pred, dim1=-2, dim2=-1)
    return ideal_eigenvalues


def compute_limit_cases(
    val_loader: DataLoader,
) -> tuple[tuple[float, float], tuple[float, float]]:
    """computes the validation loss of the empirical and ideal models by averaging the loss over n_batch batches"""
    empirical = test_model(val_loader, empirical_model, n_batch=5)
    ideal = test_model(val_loader, ideal_model, n_batch=5, leaky_model=True)
    return empirical, ideal


# UTILS TO SAVE RESULTS


def load_json() -> list[dict]:
    """loads the results of the different experiments from the json file"""
    with open("./results_two_models.json", mode="r") as f:
        return json.load(f)


def save_to_json(data: list[dict]) -> None:
    """saves the results of the different experiments to the json file"""
    with open("./results_two_models.json", mode="w") as f:
        json.dump(data, f)


if __name__ == "__main__":
    # DATASET PARAMETERS
    C_PARAMS_VALUES = [(200, 1400), (100, 700), (50, 350), (150, 1050), (250, 1750)]
    MATRIX_PER_PARAMS = 200
    MAX_BLOCKS = 49
    MIN_BLOCKS = 20
    MAX_CORRELATION = 0.2
    MIN_CORRELATION = 0.01

    # MODEL PARAMETERS
    CONTEXT_DIM = 20
    BATCH_SIZE = 8

    # TRAINING PARAMETERS
    NB_EXPERIMENTS = 10
    LEARNING_RATE = 2e-4
    EPOCHS = 80

    for _ in range(NB_EXPERIMENTS):
        print("\n\n\nNEW EXPERIMENT\n")
        train_loader, val_loader, full_model, baseline_model = gen_new_dataset_models()
        train_model(
            full_model,
            baseline_model,
            train_loader,
            val_loader,
            epochs=EPOCHS,
            lr=LEARNING_RATE,
        )
        empirical, ideal = compute_limit_cases(val_loader)
        match_data = {
            "model_full": full_model.validation_loss,
            "model_baseline": baseline_model.validation_loss,
            "empirical": empirical,
            "ideal": ideal,
            "score_full": np.mean(np.array(full_model.validation_loss[-20:])),
            "score_baseline": np.mean(np.array(baseline_model.validation_loss[-20:])),
        }
        if os.path.exists("./results_two_models.json"):
            data = load_json()
        else:
            data = []
        data.append(match_data)
        save_to_json(data)

        # delete the dataloaders and models to free memory for the next experiment
        del train_loader, val_loader, full_model, baseline_model
