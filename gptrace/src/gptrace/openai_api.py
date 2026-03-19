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

"""Retrieve embeddings of traces from OpenAI."""

import logging
from argparse import Namespace
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from json import dumps as json_dumps
from json import loads as json_loads
from os import getenv
from pathlib import Path
from pickle import dump as pickle_dump
from pickle import load as pickle_load
from time import sleep

from openai import OpenAI
from tiktoken import get_encoding as tiktoken_get_encoding
from tqdm import tqdm

from gptrace.preprocessing import DATA_NOT_AVAILABLE


class OpenAI_Client:
    """Struct that stores API client object and configuration data."""

    model: str
    max_tokens: int
    encoding: str
    dimension: int
    client: OpenAI
    batch_max_num: int
    batch_max_size: int

    def __init__(
        self,
        model: str,
        max_tokens: int,
        encoding: str,
        dimension: int,
        client: OpenAI,
        batch_max_num: int,
        batch_max_size: int,
    ):
        """Initialize OpenAI_Client object."""
        self.model = model
        self.max_tokens = max_tokens
        self.encoding = encoding
        self.dimension = dimension
        self.client = client
        self.batch_max_num = batch_max_num
        self.batch_max_size = batch_max_size


def create_openai_client(dim: int) -> OpenAI_Client:
    """Create OpenAI_Client."""
    return OpenAI_Client(
        model="text-embedding-3-large",
        max_tokens=8191,
        encoding="cl100k_base",
        dimension=dim,
        client=OpenAI(
            api_key=getenv("OPENAI_API_KEY"),
        ),
        # See https://platform.openai.com/docs/guides/batch/rate-limits
        # This could be 50000 but we will leave some room for errors
        batch_max_num=49990,
        # This could be 100 * 1024 * 1024 but we will leave some room for errors
        batch_max_size=100 * 1000 * 1000,
    )


# Adapted from https://cookbook.openai.com/examples/embedding_long_inputs
def batched(tokens: list[int], n: int) -> Generator[tuple[int, ...], None, None]:
    """Batch data into tuples of length n (the last batch may be shorter)."""
    if n < 1:
        raise ValueError("Chunk length must be at least one")
    it = iter(tokens)
    while batch := tuple(islice(it, n)):
        yield batch


# Adapted from https://cookbook.openai.com/examples/embedding_long_inputs
def chunked_tokens(
    string: str, encoding_name: str, chunk_length: int
) -> Generator[tuple[int, ...], None, None]:
    """Split up string into chunks."""
    encoding = tiktoken_get_encoding(encoding_name)
    tokens: list[int] = encoding.encode(string)
    chunks_iterator = batched(tokens, chunk_length)
    yield from chunks_iterator


def get_tasks(openai_client: OpenAI_Client, string: str, task_hash: str) -> str:
    """Create new task struct."""
    task = {
        "custom_id": task_hash,
        "method": "POST",
        "url": "/v1/embeddings",
        "body": {
            "model": openai_client.model,
            "input": string,
        },
    }
    json_dump = json_dumps(task) + "\n"

    return json_dump


def get_batches(openai_client: OpenAI_Client, tasks: list[str]) -> list[str]:
    """Create batches from task structs."""
    batches: list[str] = []
    current_batch = ""
    current_size = 0
    current_tasks = 0

    for task in tasks:
        task_size = len(task.encode("utf-8"))
        # Check if batch size is still within OpenAI limits
        if (
            current_size + task_size > openai_client.batch_max_size
            or current_tasks > openai_client.batch_max_num
        ):
            # If not, create a new batch
            batches.append(current_batch)
            current_batch = task
            current_size = task_size
            current_tasks = 1
        else:
            current_batch += task
            current_size += task_size
            current_tasks += 1

    if current_batch != "":
        batches.append(current_batch)

    return batches


def openai_batch_api_call(
    openai_client: OpenAI_Client, batches: list[str], batches_dir: Path
) -> list[str]:
    """Make OpenAI batch API call."""
    batch_job_ids: list[str] = []

    for i, batch in enumerate(batches):
        batch_file = batches_dir / f"batch_{i}.jsonl"
        with open(batch_file, "w") as b:
            b.write(batch)

        # Upload and start batch
        uploaded_file = openai_client.client.files.create(
            file=open(batch_file, "rb"), purpose="batch"
        )
        batch_job = openai_client.client.batches.create(
            input_file_id=uploaded_file.id,
            endpoint="/v1/embeddings",
            completion_window="24h",
        )

        batch_job_ids.append(batch_job.id)

    logging.info(f"Started {len(batches)} batches")

    return batch_job_ids


def collect_openai_single_batch_result(
    openai_client: OpenAI_Client, batch_job_id: str, result_path: Path
) -> bool:
    """Collect results of single OpenAI batch request."""
    # Check if batch is completed
    batch_job = openai_client.client.batches.retrieve(batch_job_id)
    while batch_job.status != "completed":
        batch_job = openai_client.client.batches.retrieve(batch_job_id)
        sleep(5)

    # Retrieve completed results
    result_file_id = batch_job.output_file_id
    try:
        if result_file_id is None:
            raise ValueError

        result = openai_client.client.files.content(result_file_id).content
    except ValueError as e:
        # Catch possible collection errors
        logging.error(f"Error during collection of OpenAI batch results: {e}")
        return False

    # Store batch results to file
    with open(result_path, "wb") as r:
        r.write(result)

    logging.info(f"Batch finished: {result_path}")
    return True


def collect_openai_single_batch_result_helper(
    t: tuple[OpenAI_Client, str, Path],
) -> bool:
    """Provide helper for collect_openai_single_batch_result to executor.map."""
    return collect_openai_single_batch_result(t[0], t[1], t[2])


def collect_openai_batch_results(
    openai_client: OpenAI_Client, batch_job_ids: list[str], results_dir: Path
) -> bool:
    """Wait for results of of OpenAI batch requests."""
    args_list: list[tuple[OpenAI_Client, str, Path]] = []
    for i, job_id in enumerate(batch_job_ids):
        args_list.append((openai_client, job_id, results_dir / f"result_{i}.jsonl"))

    # Create separate thread for each batch
    with ThreadPoolExecutor() as executor:
        results = list(
            executor.map(collect_openai_single_batch_result_helper, args_list)
        )

    # Check if all results were successfully retrieved
    overall = True
    for i, result in enumerate(results):
        if not result:
            job_id = batch_job_ids[i]
            logging.error(f"Batch with id {job_id} did not finish successfully")
            overall = False

    return overall


def process_openai_batch_results(
    results_dir: Path,
    embeddings_dir: Path,
) -> dict[str, list[float]]:
    """Process OpenAI batch results."""
    result_files = results_dir.glob("result_*.jsonl")
    results = []
    embedding_hash_dict: dict[str, list[float]] = {}

    # Read results from files
    for result_file in result_files:
        with open(result_file) as r:
            for line in r:
                json_object = json_loads(line.strip())
                results.append(json_object)

    # Parse results and extract embeddings
    for res in results:
        item_hash = res["custom_id"]
        embedding = res["response"]["body"]["data"][0]["embedding"]
        embedding_hash_dict[item_hash] = embedding

        # Store final embedding to file
        embedding_path = embeddings_dir / item_hash
        embedding_path.parent.mkdir(exist_ok=True)
        with open(embedding_path, "wb") as e:
            pickle_dump(embedding, e)

    return embedding_hash_dict


def prepare_openai_batch_data(
    args: Namespace,
    crash_data_dict: dict[Path, dict[str, str]],
    openai_client: OpenAI_Client | None,
) -> tuple[dict[str, list[float]], list[str], list[str]]:
    """Check which embeddings need to be computed and prepare OpenAI batch tasks."""
    embedding_hash_dict: dict[str, list[float]] = {}
    tasks: list[str] = []
    hashes: list[str] = []

    key_list = ["trace"]
    if args.asan_dir is not None:
        key_list.append("asan")
    if args.remove_arguments_extra:
        key_list.append("no_args_trace")

    (args.cache_dir / "batches").mkdir(exist_ok=True)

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

                logging.debug(f"Need {key} embedding for {trace_path}: {item_hash}")

                if args.no_llm:
                    tasks.append("dummy")
                    hashes.append(item_hash)
                    logging.debug(
                        f"Will not make API request for {trace_path}: {item_hash}"
                    )
                    continue
                elif openai_client is None:
                    raise RuntimeError("OpenAI client is not setup")

                item = get_tasks(openai_client, crash_data[key], item_hash)
                tasks.append(item)
                hashes.append(item_hash)

    return embedding_hash_dict, hashes, tasks


def get_embeddings_openai_batch(
    args: Namespace,
    crash_data_dict: dict[Path, dict[str, str]],
    openai_client: OpenAI_Client | None,
) -> dict[str, list[float]]:
    """Get LLM embeddings using OpenAI batch requests."""
    embedding_hash_dict, _, tasks = prepare_openai_batch_data(
        args, crash_data_dict, openai_client
    )

    if tasks == []:
        logging.info("Already have embeddings for all traces.")
    else:
        logging.info(f"Missing {len(tasks)} embeddings")

        # Make batch requests (unless llm is "none")
        if args.no_llm:
            logging.info(f"Will not make API request for {len(tasks)} embeddings")
        else:
            if openai_client is None:
                raise RuntimeError("OpenAI client is not setup")

            batches = get_batches(openai_client, tasks)
            batch_job_ids = openai_batch_api_call(
                openai_client, batches, args.cache_dir / "batches"
            )
            collect_openai_batch_results(
                openai_client, batch_job_ids, args.cache_dir / "batches"
            )
            new_embedding_hash_dict = process_openai_batch_results(
                args.cache_dir / "batches",
                args.cache_dir / "embeddings",
            )
            embedding_hash_dict.update(new_embedding_hash_dict)

    return embedding_hash_dict
