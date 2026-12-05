'''Archive verified duplicate TensorBoard events from completed mirrored runs.'''

import argparse
from itertools import zip_longest
from pathlib import Path

from tensorboard.backend.event_processing.event_file_loader import RawEventFileLoader
from tensorboard.compat.proto.event_pb2 import Event


def payloads(path):
    for chunk in RawEventFileLoader(str(path)).Load():
        event = Event.FromString(chunk)
        if not event.HasField("file_version"):
            yield chunk, any(value.tag == "run/summary/text_summary" for value in event.summary.value)


def verified_pair(primary, canonical):
    complete = False
    for left, right in zip_longest(payloads(primary), payloads(canonical)):
        if left != right:
            return False
        complete = complete or left[1]
    return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Parent of the training and tensorboard directories.")
    parser.add_argument("--apply", action="store_true", help="Rename confirmed copies in place.")
    args = parser.parse_args()
    root = args.root.resolve()
    training, canonical = root / "training", root / "tensorboard"
    for summary in sorted(training.rglob("training_summary.json")):
        run = summary.parent
        archived = sorted((run / "tensorboard").glob("events.out.tfevents.*"))
        events = sorted((canonical / run.relative_to(training)).glob("events.out.tfevents.*"))
        if not archived:
            continue
        if len(archived) != 1 or len(events) != 1:
            print(f"Skip ambiguous event files: {run}", flush=True)
            continue
        primary, live = archived[0].resolve(), events[0].resolve()
        if not primary.is_relative_to(training.resolve()) or not live.is_relative_to(canonical.resolve()):
            raise ValueError(f"Event file outside its expected directory: {run}")
        stats_before = [(file.stat().st_size, file.stat().st_mtime_ns) for file in (primary, live)]
        if not verified_pair(primary, live):
            print(f"Skip different or unfinished events: {run}", flush=True)
            continue
        if stats_before != [(file.stat().st_size, file.stat().st_mtime_ns) for file in (primary, live)]:
            print(f"Skip changing events: {run}", flush=True)
            continue
        archive = primary.with_name(primary.name.removeprefix("events.out.tfevents.") + ".event_backup")
        if archive.exists():
            print(f"Skip archive name collision: {archive}", flush=True)
            continue
        if args.apply:
            try:
                primary.rename(archive)
            except PermissionError as error:
                print(f"Skip in-use event: {primary} ({error})", flush=True)
                continue
        label = "Archived" if args.apply else "Verified"
        print(f"{label}: {primary.relative_to(root)}", flush=True)


if __name__ == "__main__":
    main()
