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

"""Collect crash data for supplied crashing inputs."""

import logging
from argparse import ArgumentParser, HelpFormatter, Namespace
from functools import partial
from multiprocessing import Pool, cpu_count
from os import environ
from pathlib import Path
from subprocess import DEVNULL, CalledProcessError, TimeoutExpired
from subprocess import run as sp_run
from sys import stdout as sys_stdout


def get_gdb_commands(binary: Path, arg_string: str, trace_path: Path) -> list[str]:
    """Return list of GDB commands."""
    asan_options = f"{environ.get('ASAN_OPTIONS')}:log_path={trace_path}_asan"
    return [
        f"file {binary}",
        f"set env ASAN_OPTIONS = {asan_options}",
        f"set args {arg_string}",
        "handle SIGSEGV nostop",
        "handle SIGFPE nostop",
        "run",
        "set confirm off",
        "set logging redirect on",
        "set logging overwrite on",
        f"set logging file {trace_path}_trace",
        "set logging on",
        "backtrace",
    ]


def get_input_indexes(bin_args: list[str]) -> list[int]:
    """Get indexes in list that need to be replaced with path to crashing input."""
    indexes: list[int] = []

    for i, arg in enumerate(bin_args):
        if arg == "@@":
            indexes.append(i)

    return indexes


def verify_crash(
    crash_path: Path,
    binary: Path,
    bin_args: list[str],
    input_indexes: list[int],
    timeout: int,
) -> tuple[Path, bool]:
    """Verify that input actually causes binary to crash."""
    if len(input_indexes) == 0:
        feed_input = crash_path.read_bytes()
        arg_list = [str(binary)] + bin_args
        arg_string = " ".join(arg_list)
        logging.debug(f"Verifying {arg_string} < {crash_path}")
    else:
        feed_input = None
        arg_list = [str(binary)] + [
            str(crash_path) if index in input_indexes else arg
            for index, arg in enumerate(bin_args)
        ]
        arg_string = " ".join(arg_list)
        logging.debug(f"Verifying {arg_string}")

    try:
        sp_run(
            arg_list,
            input=feed_input,
            check=True,
            timeout=timeout,
            stdin=DEVNULL,
            stdout=DEVNULL,
            stderr=DEVNULL,
        )
    except CalledProcessError:
        return (crash_path, True)
    except TimeoutExpired:
        return (crash_path, False)
    return (crash_path, False)


def collect_single_trace(
    crash_path: Path,
    binary: Path,
    crashes_dir: Path,
    output_dir: Path,
    bin_args: list[str],
    input_indexes: list[int],
    timeout: int,
) -> tuple[Path, bool]:
    """Generate stack trace from crashing input."""
    relative_crash_path = crash_path.relative_to(crashes_dir)
    trace_path = output_dir / relative_crash_path
    trace_path.parent.mkdir(parents=True, exist_ok=True)

    if len(input_indexes) == 0:
        arg_string = " ".join(bin_args)
        arg_string = f"{arg_string} < {crash_path}"
    else:
        filled_args = [
            str(crash_path) if index in input_indexes else arg
            for index, arg in enumerate(bin_args)
        ]
        arg_string = " ".join(filled_args)

    logging.debug(f"Running {arg_string}")

    gdb_cmds = get_gdb_commands(binary, arg_string, trace_path)
    arg_list = ["gdb", "-q", "--batch"]
    for cmd in gdb_cmds:
        arg_list += ["-ex", cmd]

    try:
        sp_run(
            arg_list,
            check=True,
            timeout=timeout,
            stdin=DEVNULL,
            stdout=DEVNULL,
            stderr=DEVNULL,
        )
    except CalledProcessError as e:
        logging.error(f"GDB error while running {crash_path}: {e}")
        return (crash_path, False)
    except TimeoutExpired:
        logging.info(
            f"Could not finish executing {crash_path} before timeout of {timeout}s"
            " expired"
        )
        return (crash_path, False)

    return (crash_path, True)


class CustomHelpFormatter(HelpFormatter):
    """Custom format for help string."""

    def _format_usage(self, usage, actions, groups, prefix=None):
        std_format = super()._format_usage(usage, actions, groups, prefix).strip("\n")
        custom_format = (
            f"{std_format} -- /path/to/binary --some-args @@ --more-args\n"
            "The `@@` will be replaced with the path of the inputs. "
            "If no `@@` is supplied, inputs will be supplied to stdin.\n\n"
        )
        return custom_format


def parse_args(raw_args: list[str] | None) -> tuple[Namespace, list[str]]:
    """Parse arguments."""
    parser = ArgumentParser(
        description="Collect crash data for supplied crashing inputs",
        formatter_class=CustomHelpFormatter,
    )
    parser.add_argument(
        "-c",
        "--crashes_dir",
        required=True,
        type=Path,
        help="Path to directory with crashing inputs",
    )
    parser.add_argument(
        "-j",
        "--jobs",
        type=int,
        help="Number of requested parallel jobs for multiprocessing; Default: 1",
        default=1,
    )
    parser.add_argument(
        "-l",
        "--log_file",
        type=Path,
        help="Path to log file; Default: sys.stdout",
    )
    parser.add_argument(
        "-o",
        "--output_dir",
        type=Path,
        help="Directory where the crash data will be stored;"
        " Default: $crashes_dir/collected_data",
    )
    parser.add_argument(
        "-t",
        "--timeout",
        type=int,
        help="Time in seconds after which execution will be canceled; Default: 60",
        default=60,
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose output; Default: False",
    )
    parser.add_argument(
        "--verify_crash",
        action="store_true",
        help="Verify crashing behavior of input before trying to collect crash"
        " data; Default: False",
    )

    # Capture arguments to binary that occur after --
    return parser.parse_known_args(raw_args)


def config(raw_args: list[str] | None) -> tuple[Namespace, list[str]]:
    """Parse arguments and do setup stuff."""
    args, bin_args = parse_args(raw_args)

    # Configure logging
    if not args.log_file:
        if args.verbose:
            logging.basicConfig(stream=sys_stdout, level=logging.DEBUG, force=True)
        else:
            logging.basicConfig(stream=sys_stdout, level=logging.INFO, force=True)
    else:
        args.log_file.touch(exist_ok=True)
        if args.verbose:
            logging.basicConfig(
                filename=args.log_file,
                filemode="w",
                level=logging.DEBUG,
                force=True,
            )
        else:
            logging.basicConfig(
                filename=args.log_file,
                filemode="w",
                level=logging.INFO,
                force=True,
            )

    if bin_args and bin_args[0] == "--":
        bin_args.pop(0)
    else:
        raise ValueError('Supply path to binary and all arguments to it after "--"')

    args.binary = Path(bin_args.pop(0))
    if not args.binary.is_file():
        raise RuntimeError(f"Supplied binary does not exist: {args.binary}")

    # Get absolute path
    args.binary = args.binary.absolute()

    args.jobs = min(args.jobs, cpu_count())

    # Check for crashes_dir
    if not args.crashes_dir.is_dir():
        raise RuntimeError(
            f"Supplied crashes_dir directory does not exist: {args.crashes_dir}"
        )

    # Get absolute path
    args.crashes_dir = args.crashes_dir.absolute()

    # Create output directory if it does not exist yet
    if args.output_dir is None:
        args.output_dir = args.crashes_dir / "collected_data"

    # Get absolute path
    args.output_dir = args.output_dir.absolute()
    args.output_dir.mkdir(exist_ok=True)

    logging.debug(f"collect_data arguments: {args}")
    logging.debug(f"binary arguments: {bin_args}")

    return args, bin_args


def collect_data(raw_args: list[str] | None = None):
    """Collect crash data for supplied crashing inputs."""
    args, bin_args = config(raw_args)

    processing_pool = Pool(args.jobs)

    # Get crash paths from input directory
    crash_paths = args.crashes_dir.glob("**/*")
    crash_paths = sorted(
        [
            crash_path.absolute()
            for crash_path in crash_paths
            if crash_path.is_file()
            and (not crash_path.is_relative_to(args.output_dir.absolute()))
        ]
    )

    input_indexes = get_input_indexes(bin_args)

    if args.verify_crash:
        logging.info("Verifying crashing behavior of supplied inputs")
        verify_crash_partial = partial(
            verify_crash,
            binary=args.binary,
            bin_args=bin_args,
            input_indexes=input_indexes,
            timeout=args.timeout,
        )
        verified_behavior = processing_pool.map(verify_crash_partial, crash_paths)

        verified_crashes = [result[0] for result in verified_behavior if result[1]]
        verified_crashes.sort()
        logging.info(f"Verified crashing behavior of {len(verified_crashes)} inputs")
        logging.info(
            "Failed to verify crashing behavior of"
            f" {len(crash_paths) - len(verified_crashes)} inputs"
        )
    else:
        verified_crashes = crash_paths

    logging.info("Collecting crash data for supplied inputs")
    collect_single_trace_partial = partial(
        collect_single_trace,
        binary=args.binary,
        crashes_dir=args.crashes_dir,
        output_dir=args.output_dir,
        bin_args=bin_args,
        input_indexes=input_indexes,
        timeout=args.timeout,
    )

    trace_results = processing_pool.map(collect_single_trace_partial, verified_crashes)

    successful_traces = [result for result in trace_results if result[1]]

    logging.info(f"Collected {len(successful_traces)}")


if __name__ == "__main__":
    collect_data()
