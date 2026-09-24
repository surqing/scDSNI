import argparse
import math
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler


CELL_TYPES = ("hESC", "hHEP", "mDC", "mESC", "mHSC-E", "mHSC-GM", "mHSC-L")


def fit_st_gmm(expression, pseudotime):
    values = expression.to_numpy(dtype=np.float64)
    pseudotime = np.asarray(pseudotime, dtype=np.float64).reshape(-1)
    component_count = min(10, values.shape[0], values.shape[1] - 1)
    pca_scores = PCA(
        n_components=component_count,
        svd_solver="full",
        random_state=42,
    ).fit_transform(values.T)
    features = StandardScaler().fit_transform(
        np.column_stack((pseudotime, pca_scores))
    )

    records = []
    fitted_models = {}
    for stage_count in range(2, min(20, len(pseudotime)) + 1):
        model = GaussianMixture(
            n_components=stage_count,
            covariance_type="full",
            tol=1e-3,
            reg_covar=1e-5,
            max_iter=500,
            n_init=20,
            init_params="kmeans",
            random_state=42,
        )
        try:
            model.fit(features)
        except (FloatingPointError, ValueError, np.linalg.LinAlgError):
            continue
        records.append((float(model.bic(features)), stage_count))
        fitted_models[stage_count] = model

    if not records:
        raise RuntimeError("All ST-GMM candidates failed")
    _, selected_k = min(records)
    selected_model = fitted_models[selected_k]
    if not selected_model.converged_:
        raise RuntimeError("The BIC-selected ST-GMM did not converge")

    component_order = np.argsort(selected_model.means_[:, 0], kind="mergesort")
    posterior = selected_model.predict_proba(features)[:, component_order]
    labels = posterior.argmax(axis=1).astype(np.int64)
    stage_counts = np.bincount(labels, minlength=selected_k)
    if np.any(stage_counts == 0):
        raise RuntimeError("The BIC-selected ST-GMM contains an empty stage")

    bic_values = sorted(item[0] for item in records)
    delta_bic = bic_values[1] - bic_values[0] if len(bic_values) > 1 else float("nan")
    return labels, selected_k, delta_bic


def load_expression_and_stages(dataset_dir):
    expression = pd.read_csv(dataset_dir / "BL--ExpressionData.csv", index_col=0)
    pseudotime = pd.read_csv(dataset_dir.parent / "PseudoTime.csv", index_col=0)
    common_cells = [cell for cell in expression.columns if cell in pseudotime.index]
    if not common_cells:
        raise ValueError("Expression and pseudotime data have no common cells")
    if len(common_cells) != expression.shape[1]:
        missing_count = expression.shape[1] - len(common_cells)
        print(f"Warning: pseudotime is missing {missing_count} expression cells")

    expression = expression.loc[:, common_cells]
    pseudotime = pseudotime.loc[common_cells]
    ordered_cells = sorted(
        common_cells,
        key=lambda cell: (
            float(pseudotime.at[cell, pseudotime.columns[0]]),
            str(cell),
        ),
    )
    expression = expression.loc[:, ordered_cells]
    pseudotime_values = pseudotime.loc[
        ordered_cells, pseudotime.columns[0]
    ].to_numpy(dtype=np.float64)
    labels, stage_count, delta_bic = fit_st_gmm(expression, pseudotime_values)

    rows = np.arange(len(labels))
    cell_to_stage = sparse.csr_matrix(
        (np.ones(len(labels), dtype=np.float32), (rows, labels)),
        shape=(len(labels), stage_count),
    )
    print(
        f"Selected {stage_count} stages; delta-BIC to runner-up: {delta_bic:.3f}; "
        f"stage sizes: {np.bincount(labels, minlength=stage_count).tolist()}"
    )
    return expression, cell_to_stage


def discretize_expression(expression, bin_count=20):
    cells_by_genes = expression.T
    discretized_columns = {}
    for gene in cells_by_genes.columns:
        values = cells_by_genes[gene].copy()
        nonzero = values[values != 0]
        if nonzero.empty:
            discretized_columns[gene] = pd.Series(0, index=values.index)
            continue

        logged = np.log(nonzero.to_numpy())
        lower = max(float(logged.mean() - 2 * logged.std()), float(logged.min()))
        upper = min(float(logged.mean() + 2 * logged.std()), float(logged.max()))
        width = 1.0 if upper == lower else (upper - lower) / bin_count
        discretized = values.apply(
            lambda value: 0
            if value == 0
            else math.floor((math.log(value) - lower) / width)
        )
        discretized[discretized >= bin_count] = bin_count - 1
        discretized[discretized < 0] = 0
        discretized = discretized + 1
        discretized[values == 0] = 0
        discretized_columns[gene] = discretized

    return pd.DataFrame(discretized_columns).T.to_numpy(dtype=np.float32)


def build_features(discretized, cell_to_stage, group_count=100):
    expression_graph = sparse.csr_matrix(discretized)
    stage_features = expression_graph @ cell_to_stage
    stage_sizes = np.asarray(cell_to_stage.sum(axis=0)).reshape(-1).astype(np.float32)
    stage_features = stage_features @ sparse.diags(
        1.0 / np.maximum(stage_sizes, 1.0)
    )

    actual_group_count = min(group_count, discretized.shape[0])
    stage_dense = stage_features.toarray()
    group_labels = KMeans(
        n_clusters=actual_group_count,
        random_state=42,
        n_init=10,
    ).fit_predict(stage_dense)
    gene_to_group = sparse.csr_matrix(
        (
            np.ones(discretized.shape[0], dtype=np.float32),
            (np.arange(discretized.shape[0]), group_labels),
        ),
        shape=(discretized.shape[0], actual_group_count),
    )
    group_features = expression_graph @ (expression_graph.T @ gene_to_group)
    return stage_features, group_features, gene_to_group


def load_split(path):
    frame = pd.read_csv(path, index_col=0)
    required = {"TF", "Target", "Label"}
    if not required.issubset(frame.columns):
        raise ValueError(f"{path} must contain TF, Target, and Label columns")
    return frame


def build_samples(frame, stage_features, group_features, gene_count):
    stage_dense = stage_features.toarray().astype(np.float32)
    group_dense = group_features.toarray().astype(np.float32)
    tf_index = frame["TF"].to_numpy(dtype=np.int64)
    target_index = frame["Target"].to_numpy(dtype=np.int64)
    labels = frame["Label"].to_numpy(dtype=np.float32).reshape(-1, 1)
    if (
        np.any(tf_index < 0)
        or np.any(target_index < 0)
        or np.any(tf_index >= gene_count)
        or np.any(target_index >= gene_count)
    ):
        raise ValueError("A split contains a TF or Target index outside the gene universe")

    return np.column_stack(
        (
            tf_index,
            stage_dense[tf_index],
            group_dense[tf_index],
            target_index,
            stage_dense[target_index],
            group_dense[target_index],
            labels,
        )
    ).astype(np.float32)


def preprocess(dataset_dir):
    expression, cell_to_stage = load_expression_and_stages(dataset_dir)
    discretized = discretize_expression(expression)
    stage_features, group_features, gene_to_group = build_features(
        discretized, cell_to_stage
    )

    split_names = ("Train_set.csv", "Validation_set.csv", "Test_set.csv")
    samples = [
        build_samples(
            load_split(dataset_dir / split_name),
            stage_features,
            group_features,
            expression.shape[0],
        )
        for split_name in split_names
    ]
    output_path = dataset_dir / "pre-processed_data.pkl"
    with output_path.open("wb") as handle:
        for item in samples:
            pickle.dump(item, handle, pickle.HIGHEST_PROTOCOL)
        pickle.dump(gene_to_group, handle, pickle.HIGHEST_PROTOCOL)
        pickle.dump(cell_to_stage, handle, pickle.HIGHEST_PROTOCOL)
        pickle.dump(gene_to_group.shape[1], handle, pickle.HIGHEST_PROTOCOL)
        pickle.dump(cell_to_stage.shape[1], handle, pickle.HIGHEST_PROTOCOL)

    print(
        "Prepared train/validation/test samples: "
        + ", ".join(str(item.shape) for item in samples)
    )
    print(f"Saved preprocessing cache to {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Preprocess one scDSNI dataset")
    parser.add_argument("--cell-type", choices=CELL_TYPES, default="hESC")
    parser.add_argument("--num", choices=(500, 1000), default=500, type=int)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(__file__).resolve().parent / "data",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    dataset_dir = args.data_root / args.cell_type / f"TFs+{args.num}"
    preprocess(dataset_dir)


if __name__ == "__main__":
    main()
