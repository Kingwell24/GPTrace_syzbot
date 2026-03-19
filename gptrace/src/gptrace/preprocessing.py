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

"""Do preprocessing for gptrace."""

import hashlib
import logging
from argparse import Namespace
from pathlib import Path
from re import MULTILINE as re_MULTILINE
from re import sub as re_sub

DATA_NOT_AVAILABLE = "GPTrace data not available"
MAX_DUPLICATE_FRAME_NUMBER = 20


def rm_filename(trace: str) -> str:
    """Remove filename parameter from trace."""
    return re_sub(r"filename=[^ ]+ \"[^\"]+\"", "", trace)


def rm_parentheses(trace: str) -> str:
    """Remove function arguments from trace."""
    return re_sub(r"\(.*\)", "", trace)


def rm_duplicate_frames(trace: str) -> str:
    """Remove duplicate frames from trace."""
    unique_frames: set[str] = set()
    resulting_trace: list[str] = []

    # Regex pattern to match the frame number (e.g., #28)
    frame_number_pattern = r"^\s*#\d+\s*"

    for num, frame in enumerate(trace.split("\n")):
        if num <= MAX_DUPLICATE_FRAME_NUMBER:
            resulting_trace.append(frame)
            continue

        # Remove the frame number
        stripped_frame = re_sub(frame_number_pattern, "", frame)

        # Check if frame is duplicate
        if stripped_frame not in unique_frames:
            unique_frames.add(stripped_frame)
            resulting_trace.append(frame)

    return "\n".join(resulting_trace)


def modify_trace(args: Namespace, trace: str) -> str:
    """Apply preprocessing filters to trace."""
    if args.remove_arguments:
        # Remove function arguments
        trace = rm_parentheses(trace)
    else:
        # Remove just the filename parameter
        trace = rm_filename(trace)

    if args.remove_duplicate_frames:
        # Remove duplicate frames
        trace = rm_duplicate_frames(trace)

    return trace


def rm_legend(asan_report: str) -> str:
    """Remove Shadow byte legend from asan reports."""
    return asan_report.split("Shadow byte legend")[0]


def rm_shadow_map(asan_report: str) -> str:
    """Remove Shadow byte map from asan reports."""
    return asan_report.split("Shadow bytes around")[0]


def rm_pid(asan_report: str) -> str:
    """Remove ==PID== from asan reports."""
    asan_report = re_sub(r"==[\d]+[=]*", "", asan_report)

    return asan_report


def rm_trace(asan_report: str) -> str:
    """Remove stack trace from asan reports."""
    # Split report into blocks separated by newlines
    blocks = asan_report.split("\n\n")
    trace_block = blocks[0]
    trace_block = re_sub(r"^\s*#\d+\s*.*$", "", trace_block, flags=re_MULTILINE)
    modified_report = "\n".join([trace_block] + blocks[1:])

    return re_sub(r"^[=\s]*$\n", "", modified_report, flags=re_MULTILINE)


def modify_asan_report(args: Namespace, asan_report: str) -> str:
    """Apply preprocessing filters to ASAN report."""
    asan_report = rm_shadow_map(asan_report)
    asan_report = rm_legend(asan_report)
    asan_report = rm_pid(asan_report)

    if args.remove_asan_traces:
        asan_report = rm_trace(asan_report)
    else:
        asan_report = rm_duplicate_frames(asan_report)

    return asan_report


def get_hashobj(data_str: str) -> "hashlib._Hash":
    """Get hash object."""
    hashobj = hashlib.sha256()
    hashobj.update(data_str.encode("utf-8"))
    return hashobj


def get_hash_bytes(data_str: str) -> bytes:
    """Get sha256 hash digest."""
    hashobj = get_hashobj(data_str)
    return hashobj.digest()


def get_hash_hex(data_str: str) -> str:
    """Get sha256 hash hexdigest."""
    hashobj = get_hashobj(data_str)
    return hashobj.hexdigest()


def read_trace_and_asan(args: Namespace, trace_path: Path) -> dict[str, str]:
    """Read crash data and collect it inside dict."""
    with open(trace_path) as trace_file:
        trace = trace_file.read()
        modified_trace = modify_trace(args, trace)
        trace_hash = get_hash_hex(modified_trace)
        if args.remove_arguments_extra:
            no_args_trace = rm_parentheses(modified_trace)
            if args.remove_duplicate_frames:
                no_args_trace = rm_duplicate_frames(no_args_trace)
            no_args_trace_hash = get_hash_hex(no_args_trace)

    crash_data = {
        "trace": modified_trace,
        "trace_hash": trace_hash,
    }

    if args.remove_arguments_extra:
        crash_data["no_args_trace"] = no_args_trace
        crash_data["no_args_trace_hash"] = no_args_trace_hash

    task_id = trace_path.absolute().relative_to(args.input_dir)

    if args.asan_dir is not None:
        asan_path = args.asan_dir / task_id
        try:
            with open(asan_path) as asan_file:
                asan_report = asan_file.read()
                modified_asan_report = modify_asan_report(args, asan_report)
        except OSError:
            modified_asan_report = DATA_NOT_AVAILABLE

        asan_hash = get_hash_hex(modified_asan_report)

        crash_data["asan"] = modified_asan_report
        crash_data["asan_hash"] = asan_hash

    # Compute total hash
    hash_input = ""
    for key, value in crash_data.items():
        if key.endswith("_hash"):
            hash_input += value

    total_hash = get_hash_hex(hash_input)
    crash_data["hash"] = total_hash

    return crash_data


def get_duplicates(
    args: Namespace, trace_paths: list[Path]
) -> tuple[dict[Path, list[Path]], dict[Path, dict[str, str]]]:
    """Collect crash data and all traces in a dictionary that are duplicates."""
    traces_by_hash_dict: dict[str, Path] = {}
    duplicates_dict: dict[Path, list[Path]] = {}
    data_dict: dict[Path, dict[str, str]] = {}

    duplicate_count = 0

    full_hashes: list[str] = []
    short_hashes: dict[str, int] = {}

    for trace_path in trace_paths:
        crash_data = read_trace_and_asan(args, trace_path)

        if args.asan_dir is not None and crash_data.get("asan") == DATA_NOT_AVAILABLE:
            logging.debug(f"No ASan report available for {trace_path}")
            # This is only to test the ASan only config without any stack traces
            if args.asan_only:
                continue

        if args.remove_arguments_extra:
            data_hash = crash_data["no_args_trace_hash"]
            full_hash = crash_data["trace_hash"]
        else:
            data_hash = crash_data["trace_hash"]
            full_hash = crash_data["hash"]

        if (full_hash in full_hashes) or (
            data_hash in traces_by_hash_dict and short_hashes[data_hash] > 10
        ):
            duplicate_count += 1
            duplicates_dict[traces_by_hash_dict[data_hash]].append(trace_path)
        else:
            traces_by_hash_dict[data_hash] = trace_path
            duplicates_dict[trace_path] = []
            data_dict[trace_path] = crash_data

            full_hashes.append(full_hash)
            if data_hash in short_hashes:
                short_hashes[data_hash] += 1
            else:
                short_hashes[data_hash] = 1

    logging.debug(f"Exact Duplicates found: {duplicate_count}")
    logging.info(f"Files left after preprocessing: {len(duplicates_dict)}")

    return duplicates_dict, data_dict


def collect_traces(
    args,
) -> tuple[dict[Path, list[Path]], dict[Path, dict[str, str]]]:
    """Collect crash data into dictionary whose values are duplicate traces."""
    # Get trace paths from input directory
    trace_paths = args.input_dir.glob("**/*")
    trace_paths = sorted(
        [
            trace_path.absolute()
            for trace_path in trace_paths
            if trace_path.is_file()
            and (not trace_path.is_relative_to(args.output_dir.absolute()))
        ]
    )
    logging.info(f"Files matching in input directory: {len(trace_paths)}")

    # Do minor preprocessing and remove exact duplicates
    return get_duplicates(args, trace_paths)
