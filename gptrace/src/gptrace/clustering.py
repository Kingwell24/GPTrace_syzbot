# Copyright 2025 Fraunhofer AISEC
# Fraunhofer-Gesellschaft zur Förderung der angewandten Forschung e.V.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Provide clustering functions to gptrace."""

import logging
from pathlib import Path
from typing import Literal, TypedDict

from hdbscan import HDBSCAN  # type: ignore
from numpy import array as np_array
from numpy import average as np_average
from numpy import float64
from numpy.typing import NDArray
from sklearn.metrics import pairwise_distances  # type: ignore
from tqdm import tqdm

DBCV_THRESHOLD: float64 = float64(0.1)


class ClusteringResult(TypedDict):
    """Class for clustering results."""

    eps: float
    dbcv: float64
    clusters: int
    persistence: float64
    labels: list[int]


def get_min_max_dist(
    normalized_embeddings: NDArray[float64],
) -> tuple[float, float]:
    """Get minimum and maximum euclidean distance between vectors in array."""
    distances = pairwise_distances(normalized_embeddings, metric="euclidean")
    non_zero = distances[distances > 0]
    if len(non_zero) == 0:
        return 0, 0
    return non_zero.min().item(), non_zero.max().item()


def get_labels_for_noise(labels: list[int]) -> list[int]:
    """Create an individual label for each noisy data point."""
    for i, label in enumerate(labels):
        if label < 0:
            current_min = min(labels)
            labels[i] = 0
            if -1 in labels:
                labels[i] = current_min - 1
            else:
                labels[i] = -1

    return labels


def get_hdbscan_with_validity(
    normalized_embeddings: NDArray[float64],
    max_distance: float,
    cache_path: Path,
    hdbscan_jobs: int = 100,
) -> tuple[list[int], float64, float64]:
    """Compute HDBSCAN clustering with DBCV score."""
    clustering = HDBSCAN(
        min_cluster_size=2,
        min_samples=1,
        metric="euclidean",
        cluster_selection_epsilon=max_distance,
        gen_min_span_tree=True,
        allow_single_cluster=True,
        cluster_selection_method="eom",
        core_dist_n_jobs=hdbscan_jobs,
        memory=str(cache_path),
    ).fit(normalized_embeddings)

    labels = get_labels_for_noise(clustering.labels_.tolist())

    try:
        if clustering.minimum_spanning_tree_:
            validity = clustering.relative_validity_
        else:
            validity = -1
    except AttributeError:
        validity = -1

    persistence = np_average(clustering.cluster_persistence_)
    return labels, validity, persistence


def get_num_cluster(labels: list[int]) -> int:
    """Get number of clusters."""
    unique_labels = set(labels)
    return len(unique_labels)


def remove_duplicate_results(results: list[ClusteringResult]) -> list[ClusteringResult]:
    """Remove duplicate entries from list of result dictionaries."""
    clean_results = []
    track = []

    for result in results:
        record = (
            result.get("dbcv"),
            result.get("clusters"),
            result.get("persistence"),
        )
        if record not in track:
            track.append(record)
            clean_results.append(result)

    return clean_results


def result_to_str(result: ClusteringResult) -> str:
    """Make string from clustering result dictionary."""
    return (
        f"eps: {result.get('eps'):.5f}, "
        f"dbcv: {result.get('dbcv'):.5f}, "
        f"persistence: {result.get('persistence'):.5f}, "
        f"clusters: {result.get('clusters')}"
    )


def results_to_str(results: list[ClusteringResult]) -> str:
    """Make string from list of clustering result dictionaries."""
    return "\n".join([result_to_str(result) for result in results])


def best_list(
    results: list[ClusteringResult],
    key: Literal["dbcv", "persistence", "clusters"],
    num: int = 0,
    deviation: float = 0,
    reverse: bool = True,
) -> list[ClusteringResult]:
    """Get list of best entries in list of clustering result dictionaries."""
    values = [result[key] for result in results]
    if deviation < 0:
        within_deviation = results
    else:
        if reverse:
            max_value = max(values)
            within_deviation = [
                result
                for result in results
                if (result[key] / max_value) >= 1 - deviation
            ]
        else:
            min_value = min(values)
            within_deviation = [
                result
                for result in results
                if (result[key] / min_value) <= 1 + deviation
            ]

    sorted_results = sorted(
        within_deviation, key=lambda result: result[key], reverse=reverse
    )

    if num < 1:
        num = len(results)

    return sorted_results[:num]


def choose_best(results: list[ClusteringResult]) -> ClusteringResult:
    """Choose best entry from list of result dictionaries."""
    clean_results = remove_duplicate_results(results)
    best_dbcv = best_list(clean_results, "dbcv", num=10, deviation=0.2)
    logging.info(f"best_dbcv:\n{results_to_str(best_dbcv)}")
    best_persistence = best_list(best_dbcv, "persistence", num=10, deviation=0.2)
    logging.info(f"best_persistence:\n{results_to_str(best_persistence)}")
    lowest_num = best_list(
        best_persistence, "clusters", num=1, deviation=-1, reverse=False
    )

    return lowest_num[0]


def find_best_clustering(
    embeddings: list[list[float]],
    cache_path: Path,
    num_steps: int = 100,
) -> tuple[int, list[int]]:
    """Find best clustering."""
    logging.debug("\nSearching for best HDBSCAN clustering.")

    normalized_embeddings = np_array(embeddings)

    min_dist, max_dist = get_min_max_dist(normalized_embeddings)

    assert min_dist <= max_dist
    if max_dist < 1e-6:
        labels = [0 for _ in normalized_embeddings]
        return 1, labels

    stack = [(min_dist, max_dist)]

    results: list[ClusteringResult] = []

    # Do divide-and-conquer approach in range of relevant distance parameters
    for _ in tqdm(range(num_steps)):
        if not stack:
            # We have no more parameter values to check
            break
        start, end = stack.pop(0)

        # Do clustering at lower epsilon value
        labels_start, validity_start, persistence_start = get_hdbscan_with_validity(
            normalized_embeddings, start, cache_path
        )

        num_clusters_start = get_num_cluster(labels_start)

        # Record results
        result_start: ClusteringResult = {
            "eps": start,
            "dbcv": validity_start,
            "clusters": num_clusters_start,
            "persistence": persistence_start,
            "labels": labels_start,
        }
        results.append(result_start)
        logging.debug(result_to_str(result_start))

        # Do clustering at higher epsilon value
        labels_end, validity_end, persistence_end = get_hdbscan_with_validity(
            normalized_embeddings, end, cache_path
        )
        num_clusters_end = get_num_cluster(labels_end)

        # Record results
        result_end: ClusteringResult = {
            "eps": end,
            "dbcv": validity_end,
            "clusters": num_clusters_end,
            "persistence": persistence_end,
            "labels": labels_end,
        }
        results.append(result_end)
        logging.debug(result_to_str(result_end))

        # Check if both epsilon values produced the same clustering
        if num_clusters_start != num_clusters_end or validity_start != validity_end:
            # If not, add new epsilon value in the center
            mid = (start + end) / 2
            step_size = (mid - start) / num_steps
            stack.append((start + step_size, mid))
            stack.append((mid + step_size, end - step_size))

    best_result = choose_best(results)

    logging.info(f"Best clustering: {result_to_str(best_result)}")

    return best_result["clusters"], best_result["labels"]
