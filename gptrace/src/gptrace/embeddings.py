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

"""Retrieve embeddings of traces from different LLMs."""

import logging
from argparse import Namespace
from pathlib import Path

from numpy import array as np_array
from numpy import average as np_average
from numpy.linalg import norm as np_norm
from tqdm import tqdm

from gptrace.ground_truth_analysis import store_projections
from gptrace.local_llm_api import (
    LocalModel,
    create_huggingface_client,
    create_local_client,
    get_embeddings_local,
)
from gptrace.openai_api import create_openai_client, get_embeddings_openai_batch
from gptrace.preprocessing import DATA_NOT_AVAILABLE


def compute_weights(
    key_list: list[str],
    crash_data_dict: dict[Path, dict[str, str]],
    embedding_hash_dict: dict[str, list[float]],
) -> dict[str, int]:
    """Compute weights of keys for weighted average."""
    weight_dict: dict[str, int] = {}

    embeddings: dict[str, list[list[float]]] = {key: [] for key in key_list}
    embedding_hashes: dict[str, set[str]] = {key: set() for key in key_list}
    for crash_data in crash_data_dict.values():
        for key in key_list:
            if crash_data[key] == DATA_NOT_AVAILABLE:
                continue
            item_hash = crash_data[f"{key}_hash"]
            embeddings[key].append(embedding_hash_dict[item_hash])
            if item_hash not in embedding_hashes[key]:
                embedding_hashes[key].add(item_hash)

    all_other_zero = False
    except_key = ""
    for key in key_list:
        embedding_num = len(embedding_hashes[key])
        logging.info(f"len of list for key {key}: {embedding_num}")
        if embedding_num == 0:
            weight_dict[key] = 0
            continue
        if embedding_num == 1 and key.endswith("trace"):
            all_other_zero = True
            except_key = key
            break

    if all_other_zero:
        weight_dict = {key: (1 if key == except_key else 0) for key in key_list}
    else:
        weight_dict = {
            "trace": 1,
            "no_args_trace": 1,
            "asan": 1,
        }

    logging.info(f"Best weights are {weight_dict}")

    return weight_dict


def organize_embeddings(
    args: Namespace,
    crash_data_dict: dict[Path, dict[str, str]],
    embedding_hash_dict: dict[str, list[float]],
    truncated_dim: int,
) -> dict[Path, list[float]]:
    """Create dictionary of embeddings."""
    embedding_dict: dict[Path, list[float]] = {}
    key_list = ["trace"]

    if args.remove_arguments_extra:
        key_list.append("no_args_trace")

    if args.asan_dir is not None:
        key_list.append("asan")
        if args.asan_only:
            key_list = ["asan"]

    projections_dict: dict[str, list[list[float]]] = {
        key: [] for key in key_list + ["reduced"]
    }
    indices: list[Path] = []

    if args.asan_only:
        weight_dict = {
            "trace": 0,
            "no_args_trace": 0,
            "asan": 1,
        }
    else:
        weight_dict = compute_weights(key_list, crash_data_dict, embedding_hash_dict)

    for trace_path, crash_data in tqdm(crash_data_dict.items()):
        embeddings: list[list[float]] = []
        weights = []
        for key in key_list:
            if crash_data[key] == DATA_NOT_AVAILABLE:
                if args.projections:
                    projections_dict[key].append([0] * truncated_dim)
                continue

            item_hash = crash_data[f"{key}_hash"]
            embedding = embedding_hash_dict[item_hash]

            # Truncate embeddings to supplied dimension
            embedding = embedding[:truncated_dim]
            embedding = (np_array(embedding) / np_norm(embedding)).tolist()

            embeddings.append(embedding)
            weights.append(weight_dict[key])
            if args.projections:
                projections_dict[key].append(embedding)

        average = np_average(embeddings, axis=0)
        average = np_average(embeddings, axis=0, weights=weights)
        final_embedding = (average / np_norm(average)).tolist()
        embedding_dict[trace_path] = final_embedding

        if args.projections:
            task_id = trace_path.absolute().relative_to(args.input_dir)
            indices.append(task_id)
            projections_dict["reduced"].append(final_embedding)

    if args.projections:
        logging.info("Computing two-dimensional projections")
        store_projections(args.projections_path, projections_dict, indices)

    return embedding_dict


def truncated_dimension(args: Namespace, dim: int | None) -> int:
    """Validate dimension or set it if none is supplied."""
    if args.openai:
        max_dim = 3072
        llm = "OpenAI"
    else:
        if args.huggingface is not None:
            match args.huggingface:
                case LocalModel.dunzhang_stella_en_1_5b_v5:
                    max_dim = 1024
                case LocalModel.nvidia_nv_embed_v2:
                    max_dim = 4096
                case LocalModel.alibaba_nlp_gte_qwen2_7b_instruct:
                    max_dim = 3584

            llm = args.huggingface
        else:
            max_dim = -1

    if dim is None:
        return max_dim
    elif (max_dim < 0) or (dim <= max_dim):
        return dim
    else:
        raise ValueError(
            f"Dimension for {llm} embeddings must be at most {max_dim} but was {dim}"
        )


def get_embeddings(
    args: Namespace, crash_data_dict: dict[Path, dict[str, str]]
) -> dict[Path, list[float]]:
    """Get LLM embeddings."""
    truncated_dim = truncated_dimension(args, args.dim)
    if args.openai:
        # Turn down http logging
        if logging.root.level > logging.DEBUG:
            logging.getLogger("httpx").setLevel(logging.WARNING)

        openai_client = None if args.no_llm else create_openai_client(truncated_dim)

        embedding_hash_dict = get_embeddings_openai_batch(
            args, crash_data_dict, openai_client
        )
    else:
        if args.no_llm:
            local_client = None
        elif args.huggingface is not None:
            local_client = create_huggingface_client(args.huggingface, truncated_dim)
        elif args.local is not None:
            local_client = create_local_client(args.local, truncated_dim)

        embedding_hash_dict = get_embeddings_local(args, crash_data_dict, local_client)

    embedding_dict = organize_embeddings(
        args, crash_data_dict, embedding_hash_dict, truncated_dim
    )

    return embedding_dict
