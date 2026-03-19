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

"""Retrieve embeddings of traces from local LLM."""

import logging
from argparse import Namespace
from enum import Enum, auto
from pathlib import Path
from pickle import dump as pickle_dump
from pickle import load as pickle_load

from numpy.linalg import norm as np_norm
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from gptrace.preprocessing import DATA_NOT_AVAILABLE


class Local_Client:
    """Struct that stores API client object and configuration data."""

    model: str
    token_limit: int
    batch_size: int
    prompt_name: str | None
    prompt: str | None
    dimension: int

    def __init__(
        self,
        model: str,
        token_limit: int,
        batch_size: int,
        prompt_name: str | None,
        prompt: str | None,
        dimension: int,
    ):
        """Initialize Local_Client object."""
        self.model = model
        self.token_limit = token_limit
        self.batch_size = batch_size
        self.prompt_name = prompt_name
        self.prompt = prompt
        self.dimension = dimension


class LocalModel(Enum):
    """Enum for different choices of local models."""

    nvidia_nv_embed_v2 = auto()
    dunzhang_stella_en_1_5b_v5 = auto()
    alibaba_nlp_gte_qwen2_7b_instruct = auto()


def create_huggingface_client(model: LocalModel, dim: int) -> Local_Client:
    """Create Local_Client from huggingface model."""
    match model:
        case LocalModel.dunzhang_stella_en_1_5b_v5:
            return Local_Client(
                model="dunzhang/stella_en_1.5B_v5",
                token_limit=131072,
                batch_size=2,
                prompt_name="s2s_query",
                prompt=None,
                dimension=dim,
            )
        case LocalModel.nvidia_nv_embed_v2:
            query_prompt = "Given the following crash information, retrieve"
            " information for crashes that are likely caused by the same bug"
            return Local_Client(
                model="nvidia/NV-Embed-v2",
                token_limit=32768,
                batch_size=2,
                prompt_name=None,
                prompt=f"Instruct: {query_prompt}\nQuery: ",
                dimension=dim,
            )
        case LocalModel.alibaba_nlp_gte_qwen2_7b_instruct:
            query_prompt = "Instruct: Given the following crash information,"
            " retrieve stack traces that are likely caused by the same bug\n"
            "Stack Trace:"
            return Local_Client(
                model="Alibaba-NLP/gte-Qwen2-7B-instruct",
                token_limit=131072,
                batch_size=2,
                prompt_name=None,
                prompt=f"Instruct: {query_prompt}\nQuery: ",
                dimension=dim,
            )


def create_local_client(model_path: Path, dim: int) -> Local_Client:
    """Create Local_Client from local model."""
    return Local_Client(
        model=str(model_path.absolute()),
        token_limit=131072,
        batch_size=2,
        prompt_name="s2s_query",
        prompt=None,
        dimension=dim,
        #     prompt=f"Instruct: {query_prompt}\nQuery: ",
    )


def prepare_local_llm_data(
    args: Namespace,
    crash_data_dict: dict[Path, dict[str, str]],
    local_client: Local_Client | None,
) -> tuple[dict[str, list[float]], list[str], list[str]]:
    """Check which embeddings need to be computed and prepare local LLM tasks."""
    embedding_hash_dict: dict[str, list[float]] = {}
    tasks: list[str] = []
    hashes: list[str] = []

    key_list = ["trace"]
    if args.asan_dir is not None:
        key_list.append("asan")
    if args.remove_arguments_extra:
        key_list.append("no_args_trace")

    for trace_path, crash_data in tqdm(crash_data_dict.items()):
        for key in key_list:
            if crash_data[key] == DATA_NOT_AVAILABLE:
                continue

            item_hash = crash_data[f"{key}_hash"]
            item_embedding_path = args.cache_dir / "embeddings" / item_hash
            # Check if embedding has been retrieved already
            if item_embedding_path.is_file():
                # If so, read it from file
                with open(item_embedding_path, "rb") as e:
                    embedding = pickle_load(e)
                    embedding_hash_dict[item_hash] = embedding
                continue
            elif item_hash not in hashes:
                # If not, add to task list

                if args.no_llm:
                    logging.debug(
                        f"Will not make LLM request for {trace_path}: {item_hash}"
                    )
                    continue
                elif local_client is None:
                    raise RuntimeError("Local client is not setup")

                logging.debug(
                    f"Retrieving {key} embedding for {trace_path}: {item_hash}"
                )

                item = crash_data[key]
                tasks.append(item)
                hashes.append(item_hash)

    return embedding_hash_dict, hashes, tasks


def collect_embeddings(
    local_client: Local_Client,
    embeddings_dir: Path,
    hashes: list[str],
    tasks: list[str],
) -> dict[str, list[float]]:
    """Get remaining embeddings from local LLM."""
    embedding_hash_dict: dict[str, list[float]] = {}

    client = SentenceTransformer(local_client.model, trust_remote_code=True)
    client.max_seq_length = local_client.token_limit
    client.tokenizer.padding_side = "right"

    if client.tokenizer.eos_token is not None:
        prepared_tasks = [task + client.tokenizer.eos_token for task in tasks]
    else:
        prepared_tasks = tasks

    missing_embeddings = client.encode(
        prepared_tasks,
        batch_size=local_client.batch_size,
        prompt_name=local_client.prompt_name,
        normalize_embeddings=True,
    )

    for i, embedding in enumerate(missing_embeddings):
        item_hash = hashes[i]

        # Normalize embeddings
        embedding = embedding / np_norm(embedding)

        embedding_hash_dict[item_hash] = embedding

        # Store final embedding to file
        embedding_path = embeddings_dir / item_hash
        embedding_path.parent.mkdir(exist_ok=True)
        with open(embedding_path, "wb") as e:
            pickle_dump(embedding, e)

    return embedding_hash_dict


def get_embeddings_local(
    args: Namespace,
    crash_data_dict: dict[Path, dict[str, str]],
    local_client: Local_Client | None,
) -> dict[str, list[float]]:
    """Get LLM embeddings from local LLM."""
    embedding_hash_dict, hashes, tasks = prepare_local_llm_data(
        args, crash_data_dict, local_client
    )

    if tasks == []:
        logging.info("Already have embeddings for all traces.")
    else:
        logging.info(f"Missing {len(tasks)} embeddings")

        # Make requests (unless llm is "none")
        if not args.no_llm:
            if local_client is None:
                raise RuntimeError("Local client is not setup")

            new_embedding_hash_dict = collect_embeddings(
                local_client,
                args.cache_dir / "embeddings",
                hashes,
                tasks,
            )
            embedding_hash_dict.update(new_embedding_hash_dict)

    return embedding_hash_dict
