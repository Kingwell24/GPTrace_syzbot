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

"""Main gptrace entrypoint."""

import logging
from argparse import ArgumentParser, Namespace
from pathlib import Path
from pickle import dump as pickle_dump
from pickle import load as pickle_load
from sys import stdout as sys_stdout
from time import time

from numpy import unique as np_unique
from numpy import where as np_where

from gptrace.clustering import find_best_clustering
from gptrace.embeddings import get_embeddings
from gptrace.ground_truth_analysis import analyze_clustering_performance
from gptrace.local_llm_api import LocalModel
from gptrace.preprocessing import collect_traces


def parse_args(raw_args: list[str] | None) -> Namespace:
    """Parse arguments."""
    parser = ArgumentParser(
        description="GPTrace: Effective Crash Deduplication Using LLM Embeddings",
    )
    model_exclusive_group = parser.add_mutually_exclusive_group(required=True)

    parser.add_argument(
        "input_dir",
        type=Path,
        help="Directory containing the stack traces (including subdirectories)",
    )
    parser.add_argument(
        "-a",
        "--asan_dir",
        type=Path,
        help="Directory containing ASan reports (with same filenames as the traces in"
        " $input_dir); Default: None",
    )
    parser.add_argument(
        "--asan_only",
        action="store_true",
        help="Only use ASan reports (supplying a stack trace directory is still"
        " required); Default: False",
    )
    parser.add_argument(
        "-c",
        "--cache_dir",
        type=Path,
        help="Directory where LLM embeddings and clustering information will be stored;"
        " Default: $output_dir/cache",
    )
    parser.add_argument(
        "-d",
        "--dim",
        type=int,
        help="Truncate embedding vectors to this dimension; Default: 64",
    )
    parser.add_argument(
        "-g",
        "--ground_truth_analysis",
        action="store_true",
        help="Enable analysis of end result to ground-truth labeling; Default: False",
    )
    model_exclusive_group.add_argument(
        "--huggingface",
        choices=[e.name for e in LocalModel],
        help="Use a huggingface embedding model; Default: None",
    )
    parser.add_argument(
        "--keep_asan_traces",
        action="store_true",
        help="Keep stack traces contained in ASan reports; Default: False",
    )
    parser.add_argument(
        "--keep_duplicate_frames",
        action="store_true",
        help="Keep duplicate frames in stack traces; Default: False",
    )
    parser.add_argument(
        "-l",
        "--log_file",
        type=Path,
        help="Path to log file; Default: sys.stdout",
    )
    model_exclusive_group.add_argument(
        "--local",
        type=Path,
        help="Use a local embedding model stored in the supplied path; Default: None",
    )
    parser.add_argument(
        "--no_llm",
        action="store_true",
        help="Do not make any LLM requests for new embeddings and just use those that"
        " have already previously been retrieved; Default: False",
    )
    parser.add_argument(
        "--no_separate_remove_arguments",
        action="store_true",
        help="Do not keep a separate stack trace copy with removed arguments;"
        " Default: False",
    )
    parser.add_argument(
        "-o",
        "--output_dir",
        type=Path,
        help="Directory where the deduplicated clusters will be stored;"
        " Default: $input_dir/gptrace_out",
    )
    model_exclusive_group.add_argument(
        "--openai",
        action="store_true",
        help="Use OpenAI text-embedding-large-3 model; Default: False",
    )
    parser.add_argument(
        "-p",
        "--projections",
        action="store_true",
        help="Compute and store two-dimensional projections of embeddings and"
        " clusterings in $cache_dir/2d_data_svd; Default: False",
    )
    parser.add_argument(
        "-r",
        "--round",
        action="store_true",
        help="Return integer percentages in ground-truth analysis; Default: False",
    )
    parser.add_argument(
        "--remove_arguments",
        action="store_true",
        help="Remove function arguments from stack traces before computing embeddings;"
        " Default: False",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose output; Default: False",
    )
    return parser.parse_args(raw_args)


def config(raw_args: list[str] | None) -> Namespace:
    """Parse arguments and do setup stuff."""
    args = parse_args(raw_args)

    # Get absolute path
    args.input_dir = args.input_dir.absolute()

    # Create output directory if it does not exist yet
    if args.output_dir is None:
        args.output_dir = args.input_dir / "gptrace_out"

    # Get absolute path
    args.output_dir = args.output_dir.absolute()
    args.output_dir.mkdir(exist_ok=True)

    log_level = logging.DEBUG if args.verbose else logging.INFO

    # Configure logging
    if not args.log_file:
        logging.basicConfig(stream=sys_stdout, level=log_level, force=True)
    else:
        args.log_file.touch(exist_ok=True)
        logging.basicConfig(
            filename=args.log_file,
            filemode="w",
            level=log_level,
            force=True,
        )

    if not args.input_dir.is_dir():
        raise RuntimeError(
            f"Supplied input_dir directory does not exist: {args.input_dir}"
        )

    if (args.dim is not None) and (args.dim < 1):
        raise RuntimeError(f"Supplied dimension is not positive: {args.dim}")
    if (args.dim is None):
        args.dim = 64

    # Get absolute path
    args.input_dir = args.input_dir.absolute()

    if args.asan_dir is not None:
        if not args.asan_dir.is_dir():
            raise RuntimeError(
                f"Supplied asan_dir directory does not exist: {args.asan_dir}"
            )
        # Get absolute path
        args.asan_dir = args.asan_dir.absolute()

    # Create output directory if it does not exist yet
    if args.output_dir is None:
        args.output_dir = args.input_dir / "gptrace_out"

    # Get absolute path
    args.output_dir = args.output_dir.absolute()
    args.output_dir.mkdir(exist_ok=True)

    # Get absolute path
    args.output_dir = args.output_dir.absolute()

    # Create cache directory if it does not exist yet
    if args.cache_dir is None:
        args.cache_dir = args.output_dir / "cache"

    # Get absolute path
    args.cache_dir = args.cache_dir.absolute()
    args.cache_dir.mkdir(exist_ok=True)
    (args.cache_dir / "embeddings").mkdir(exist_ok=True)

    # Set huggingface model if supplied
    if args.huggingface is not None:
        args.huggingface = LocalModel[args.huggingface]

    if args.projections:
        args.projections_path = args.cache_dir / "2d_data_svd"

    # Store some arguments using different variable names
    args.remove_duplicate_frames = not args.keep_duplicate_frames
    args.remove_arguments_extra = not args.no_separate_remove_arguments
    args.remove_asan_traces = not args.keep_asan_traces

    logging.debug(f"gptrace arguments: {args}")

    return args


def write_results(
    args: Namespace,
    unique_trace_paths: list[Path],
    duplicates: dict[Path, list[Path]],
    cluster_labels: list[int],
):
    """Write clustering results to output file."""
    # Read projection data of embeddings from file
    if args.projections:
        with open(args.projections_path, "rb") as projections_path:
            projections = pickle_load(projections_path)

    # Copy clusters to results folder
    logging.debug(f"Writing results to {args.output_dir}")
    cluster_label: int
    for cluster_label in np_unique(cluster_labels):
        paths_in_cluster: list[Path] = []
        with open(args.output_dir / str(cluster_label), "w") as cluster:
            # Get index of traces that belong to this cluster
            file_index: int
            for file_index in np_where(cluster_labels == cluster_label)[0]:
                # Lookup path of file associated to this index
                trace_path = unique_trace_paths[file_index]

                # Get all traces that are duplicates of this trace
                duplicate_traces = duplicates[trace_path]

                # Collect all these traces
                duplicate_traces.append(trace_path)
                paths_in_cluster += duplicate_traces

            # Write paths to cluster file
            cluster.write("\n".join([str(f.absolute()) for f in paths_in_cluster]))

            if args.projections:
                for trace_path in paths_in_cluster:
                    # Get key that stores information in the dictionary
                    task_id = trace_path.absolute().relative_to(args.input_dir)
                    try:
                        # Store cluster label for this trace
                        projections[task_id]["cluster"] = cluster_label
                    except KeyError as e:
                        # Duplicates will trigger a KeyError
                        logging.debug(f"Failed to get projection for {task_id}: {e}")

    if args.projections:
        # Store updated projection data to file
        with open(args.projections_path, "wb") as projections_path:
            pickle_dump(projections, projections_path)


def gptrace(raw_args: list[str] | None = None):
    """Deduplicate stack traces using LLM embeddings."""
    time_start = time()
    args = config(raw_args)

    duplicates, crash_data_dict = collect_traces(args)

    # Get paths of unique traces
    unique_trace_paths = sorted(list(duplicates.keys()))

    # Handle the cases where there are no traces or just one unique trace
    if len(unique_trace_paths) == 0:
        num_clusters = 0
        cluster_labels = []
    elif len(unique_trace_paths) == 1:
        num_clusters = 1
        cluster_labels = [0]
    else:
        time_before_embedding = time()
        embedding_dict = get_embeddings(args, crash_data_dict)
        time_after_embedding = time()
        logging.info(
            f"Embedding time (s): {time_after_embedding - time_before_embedding}"
        )

        embeddings: list[list[float]] = [[] for _ in unique_trace_paths]
        for trace_path, embedding in embedding_dict.items():
            index = unique_trace_paths.index(trace_path)
            embeddings[index] = embedding

        if len(embeddings) == 0:
            num_clusters = 0
            cluster_labels = []
        else:
            num_clusters, cluster_labels = find_best_clustering(
                embeddings,
                args.cache_dir / "clustering_cache",
            )

        time_after_clustering = time()

        logging.info(
            f"Clustering time (s): {time_after_clustering - time_after_embedding}"
        )

    logging.info(f"Resulting number of clusters: {num_clusters}")
    logging.debug(f"Resulting cluster labels: {cluster_labels}")

    write_results(args, unique_trace_paths, duplicates, cluster_labels)

    time_end = time()
    logging.info(f"Total time (s): {time_end - time_start}")

    # Do ground-truth analysis
    if args.ground_truth_analysis:
        analyze_clustering_performance(
            cluster_labels,
            unique_trace_paths,
            duplicates,
            num_clusters,
            args.output_dir / "summary",
            args.round,
        )


if __name__ == "__main__":
    gptrace()
