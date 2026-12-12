#!/usr/bin/env python3
"""Schema-aware reader and CLI for spark SamplerData (.sparkprofile).

The file is a protobuf message written by spark's sampler. This tool decodes the
fields used by spark 1.10.x directly, so it works without google.protobuf or a
.proto file. Rust execution inside Crema is not visible to spark; use the mixin
handler and vanilla-frame comparison described in scripts/spark_profile/README.md.
"""

from __future__ import annotations

import argparse
import datetime as dt
import re
import struct
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

DEFAULT_KEYWORDS = (
    "crema",
    "mocha",
    "native",
    "density",
    "noise",
    "chunk",
    "palette",
    "biome",
    "aquifer",
    "carver",
    "surface",
    "lighting",
    "compression",
    "meshing",
    "bitstorage",
)


class ProfileError(RuntimeError):
    """Raised when a profile does not match the expected spark schema."""


@dataclass(frozen=True)
class Field:
    number: int
    wire_type: int
    value: int | bytes


@dataclass(frozen=True)
class StackNode:
    index: int
    class_name: str
    method_name: str
    method_desc: str
    parent_line: int | None
    line: int | None
    times_ms: tuple[float, ...]
    children: tuple[int, ...]


@dataclass(frozen=True)
class ThreadData:
    name: str
    nodes: tuple[StackNode, ...]
    roots: tuple[int, ...]
    times_ms: tuple[float, ...]


@dataclass(frozen=True)
class Metadata:
    start_ms: int | None
    end_ms: int | None
    interval_us: int | None
    ticks: int | None


@dataclass(frozen=True)
class Profile:
    path: Path
    size_bytes: int
    metadata: Metadata
    time_windows: tuple[int, ...]
    window_count: int
    threads: tuple[ThreadData, ...]


@dataclass(frozen=True)
class ThreadAnalysis:
    thread: ThreadData
    inclusive_ms: tuple[float, ...]
    self_ms: tuple[float, ...]
    negative_self_nodes: int

    @property
    def total_root_ms(self) -> float:
        return sum(self.inclusive_ms[index] for index in self.thread.roots)

    @property
    def total_thread_ms(self) -> float:
        if self.thread.times_ms:
            return sum(self.thread.times_ms)
        return self.total_root_ms


def read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while pos < len(buf):
        byte = buf[pos]
        pos += 1
        result |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return result, pos
        shift += 7
        if shift >= 70:
            raise ProfileError("varint exceeds 64 bits")
    raise ProfileError("truncated varint")


def parse_fields(buf: bytes) -> list[Field]:
    fields: list[Field] = []
    pos = 0
    while pos < len(buf):
        key, pos = read_varint(buf, pos)
        number = key >> 3
        wire_type = key & 0x07
        if number == 0:
            raise ProfileError("protobuf field number 0 is invalid")
        if wire_type == 0:
            value, pos = read_varint(buf, pos)
        elif wire_type == 1:
            end = pos + 8
            if end > len(buf):
                raise ProfileError("truncated fixed64 field")
            value = buf[pos:end]
            pos = end
        elif wire_type == 2:
            length, pos = read_varint(buf, pos)
            end = pos + length
            if end > len(buf):
                raise ProfileError("truncated length-delimited field")
            value = buf[pos:end]
            pos = end
        elif wire_type == 5:
            end = pos + 4
            if end > len(buf):
                raise ProfileError("truncated fixed32 field")
            value = buf[pos:end]
            pos = end
        else:
            raise ProfileError(f"unsupported wire type {wire_type}")
        fields.append(Field(number, wire_type, value))
    return fields


def first_field(fields: Sequence[Field], number: int) -> Field | None:
    for field in fields:
        if field.number == number:
            return field
    return None


def all_fields(fields: Sequence[Field], number: int) -> list[Field]:
    return [field for field in fields if field.number == number]


def int_field(fields: Sequence[Field], number: int) -> int | None:
    field = first_field(fields, number)
    if field is None:
        return None
    if field.wire_type != 0:
        raise ProfileError(f"field {number} expected varint, got wire {field.wire_type}")
    assert isinstance(field.value, int)
    return field.value


def bytes_field(
    fields: Sequence[Field],
    number: int,
    context: str,
    *,
    required: bool = False,
) -> bytes | None:
    field = first_field(fields, number)
    if field is None:
        if required:
            raise ProfileError(f"{context}: missing field {number}")
        return None
    if field.wire_type != 2:
        raise ProfileError(
            f"{context}: field {number} expected bytes, got wire {field.wire_type}"
        )
    assert isinstance(field.value, bytes)
    return field.value


def text_field(
    fields: Sequence[Field],
    number: int,
    context: str,
    *,
    required: bool = False,
) -> str:
    value = bytes_field(fields, number, context, required=required)
    if value is None:
        return ""
    return value.decode("utf-8", "replace")


def packed_varints(value: bytes, context: str) -> tuple[int, ...]:
    values: list[int] = []
    pos = 0
    while pos < len(value):
        item, pos = read_varint(value, pos)
        values.append(item)
    if pos != len(value):
        raise ProfileError(f"{context}: trailing bytes in packed varints")
    return tuple(values)


def packed_doubles(value: bytes, context: str) -> tuple[float, ...]:
    if len(value) % 8 != 0:
        raise ProfileError(f"{context}: packed doubles length {len(value)} is not 8-byte aligned")
    count = len(value) // 8
    return struct.unpack(f"<{count}d", value)


def parse_node(raw: bytes, index: int, context: str) -> StackNode:
    fields = parse_fields(raw)
    times_raw = bytes_field(fields, 8, context)
    children_raw = bytes_field(fields, 9, context)
    return StackNode(
        index=index,
        class_name=text_field(fields, 3, context, required=True),
        method_name=text_field(fields, 4, context, required=True),
        method_desc=text_field(fields, 7, context),
        parent_line=int_field(fields, 5),
        line=int_field(fields, 6),
        times_ms=packed_doubles(times_raw, f"{context}.times") if times_raw else (),
        children=packed_varints(children_raw, f"{context}.children") if children_raw else (),
    )


def parse_thread(raw: bytes, position: int) -> ThreadData:
    context = f"thread[{position}]"
    fields = parse_fields(raw)
    name = text_field(fields, 1, context) or f"<unnamed thread {position}>"
    nodes = tuple(
        parse_node(field.value, index, f"{context}.node[{index}]")
        for index, field in enumerate(all_fields(fields, 3))
    )
    thread_times_raw = bytes_field(fields, 4, context)
    roots_raw = bytes_field(fields, 5, context)
    roots = packed_varints(roots_raw, f"{context}.roots") if roots_raw else ()
    if not roots:
        child_set = {child for node in nodes for child in node.children}
        roots = tuple(index for index in range(len(nodes)) if index not in child_set)
    for root in roots:
        if root < 0 or root >= len(nodes):
            raise ProfileError(f"{context}: root index {root} is out of range")
    for node in nodes:
        for child in node.children:
            if child < 0 or child >= len(nodes):
                raise ProfileError(
                    f"{context}.node[{node.index}]: child index {child} is out of range"
                )
    return ThreadData(
        name=name,
        nodes=nodes,
        roots=roots,
        times_ms=packed_doubles(thread_times_raw, f"{context}.times") if thread_times_raw else (),
    )


def parse_profile(path: Path) -> Profile:
    data = path.read_bytes()
    top = parse_fields(data)
    metadata_raw = bytes_field(top, 1, "SamplerData", required=True)
    metadata_fields = parse_fields(metadata_raw)

    time_windows_raw = bytes_field(top, 6, "SamplerData")
    time_windows = (
        packed_varints(time_windows_raw, "SamplerData.time_windows")
        if time_windows_raw
        else ()
    )
    threads = tuple(
        parse_thread(field.value, position)
        for position, field in enumerate(all_fields(top, 2))
    )
    max_times = max(
        (len(node.times_ms) for thread in threads for node in thread.nodes),
        default=0,
    )
    window_count = max(len(time_windows), max_times)

    return Profile(
        path=path,
        size_bytes=len(data),
        metadata=Metadata(
            start_ms=int_field(metadata_fields, 2),
            end_ms=int_field(metadata_fields, 11),
            interval_us=int_field(metadata_fields, 3),
            ticks=int_field(metadata_fields, 12),
        ),
        time_windows=time_windows,
        window_count=window_count,
        threads=threads,
    )


def analyze_thread(thread: ThreadData) -> ThreadAnalysis:
    inclusive = [sum(node.times_ms) for node in thread.nodes]
    self_times: list[float] = []
    negative = 0
    for node in thread.nodes:
        child_total = sum(inclusive[child] for child in node.children)
        self_time = inclusive[node.index] - child_total
        if self_time < 0:
            negative += 1
            self_time = 0.0
        self_times.append(self_time)
    return ThreadAnalysis(
        thread=thread,
        inclusive_ms=tuple(inclusive),
        self_ms=tuple(self_times),
        negative_self_nodes=negative,
    )


def analyze_profile(profile: Profile) -> tuple[ThreadAnalysis, ...]:
    return tuple(analyze_thread(thread) for thread in profile.threads)


def matches_thread(name: str, needle: str | None) -> bool:
    return needle is None or needle.casefold() in name.casefold()


def node_key(node: StackNode) -> tuple[str, str]:
    return node.class_name, node.method_name


def node_label(node: StackNode) -> str:
    return f"{node.class_name}.{node.method_name}"


def short_node_label(node: StackNode) -> str:
    return f"{node.class_name.rsplit('.', 1)[-1]}.{node.method_name}"


def fmt_duration(ms: float) -> str:
    if ms >= 1000.0:
        return f"{ms / 1000.0:.2f}s"
    if ms >= 1.0:
        return f"{ms:.2f}ms"
    return f"{ms * 1000.0:.0f}us"


def fmt_times(times: Sequence[float]) -> str:
    return "[" + ", ".join(f"{value / 1000.0:.3f}" for value in times) + "]s"


def fmt_epoch_ms(value: int | None) -> str:
    if value is None:
        return "?"
    stamp = dt.datetime.fromtimestamp(value / 1000.0).astimezone()
    return stamp.isoformat(sep=" ", timespec="milliseconds")


def aggregate(
    analyses: Sequence[ThreadAnalysis],
    thread_filter: str | None,
) -> tuple[Counter[tuple[str, str]], Counter[tuple[str, str]], Counter[tuple[str, str]]]:
    self_by_key: Counter[tuple[str, str]] = Counter()
    inclusive_by_key: Counter[tuple[str, str]] = Counter()
    count_by_key: Counter[tuple[str, str]] = Counter()
    for analysis in analyses:
        if not matches_thread(analysis.thread.name, thread_filter):
            continue
        for node in analysis.thread.nodes:
            key = node_key(node)
            self_by_key[key] += analysis.self_ms[node.index]
            inclusive_by_key[key] += analysis.inclusive_ms[node.index]
            count_by_key[key] += 1
    return self_by_key, inclusive_by_key, count_by_key


def parent_map(thread: ThreadData) -> dict[int, int]:
    parents: dict[int, int] = {}
    for node in thread.nodes:
        for child in node.children:
            parents.setdefault(child, node.index)
    return parents


def ancestor_chain(thread: ThreadData, index: int) -> list[int]:
    parents = parent_map(thread)
    chain = [index]
    seen = {index}
    while chain[-1] in parents:
        parent = parents[chain[-1]]
        if parent in seen:
            break
        chain.append(parent)
        seen.add(parent)
    chain.reverse()
    return chain


def print_summary(profile: Profile, analyses: Sequence[ThreadAnalysis], top: int) -> None:
    metadata = profile.metadata
    duration_s = (
        (metadata.end_ms - metadata.start_ms) / 1000.0
        if metadata.start_ms is not None and metadata.end_ms is not None
        else None
    )
    node_count = sum(len(thread.nodes) for thread in profile.threads)
    root_total_ms = sum(analysis.total_root_ms for analysis in analyses)
    negative_nodes = sum(analysis.negative_self_nodes for analysis in analyses)

    print(f"profile: {profile.path}")
    print(f"size: {profile.size_bytes / 1024.0:.1f} KiB")
    print(f"start: {fmt_epoch_ms(metadata.start_ms)}")
    print(f"end:   {fmt_epoch_ms(metadata.end_ms)}")
    if duration_s is not None:
        print(f"duration: {duration_s:.3f}s")
    print(f"interval: {metadata.interval_us} us")
    print(f"ticks: {metadata.ticks}")
    print(f"time windows: {profile.window_count} (raw={list(profile.time_windows)})")
    print(f"threads: {len(profile.threads)}  nodes: {node_count}")
    print(f"sum of root inclusive: {root_total_ms / 1000.0:.2f}s")
    if negative_nodes:
        print(f"negative self-time nodes (clamped to 0): {negative_nodes}")

    self_by_key, inclusive_by_key, count_by_key = aggregate(analyses, None)
    print(f"\n== top {top} self time (all threads) ==")
    for key, self_ms in self_by_key.most_common(top):
        class_name, method_name = key
        print(
            f"{fmt_duration(self_ms):>10}  "
            f"{class_name}.{method_name}  "
            f"(frames={count_by_key[key]}, incl-frame={fmt_duration(inclusive_by_key[key])})"
        )


def cmd_summary(args: argparse.Namespace) -> None:
    profile = parse_profile(args.profile)
    analyses = analyze_profile(profile)
    print_summary(profile, analyses, args.top)


def cmd_threads(args: argparse.Namespace) -> None:
    profile = parse_profile(args.profile)
    analyses = analyze_profile(profile)
    rows = [
        analysis
        for analysis in analyses
        if matches_thread(analysis.thread.name, args.thread)
    ]
    rows.sort(key=lambda analysis: analysis.total_thread_ms, reverse=True)
    if args.limit > 0:
        rows = rows[: args.limit]

    print(f"{'thread':44} {'nodes':>7} {'roots':>5} {'thread':>10}  top self")
    for analysis in rows:
        node = max(
            analysis.thread.nodes,
            key=lambda item: analysis.self_ms[item.index],
            default=None,
        )
        top_self = (
            f"{fmt_duration(analysis.self_ms[node.index])}  {short_node_label(node)}"
            if node is not None
            else "-"
        )
        print(
            f"{analysis.thread.name[:44]:44} "
            f"{len(analysis.thread.nodes):7} "
            f"{len(analysis.thread.roots):5} "
            f"{fmt_duration(analysis.total_thread_ms):>10}  {top_self}"
        )


def cmd_top(args: argparse.Namespace) -> None:
    profile = parse_profile(args.profile)
    analyses = analyze_profile(profile)
    self_by_key, inclusive_by_key, count_by_key = aggregate(analyses, args.thread)
    source = self_by_key if args.by == "self" else inclusive_by_key
    print(
        f"thread filter: {args.thread or '<all>'}; "
        f"sort: {args.by}; frames: {sum(count_by_key.values())}"
    )
    if args.by == "inclusive":
        print("note: frame inclusive time double-counts nested frames of the same key")
    for key, value in source.most_common(args.limit):
        class_name, method_name = key
        print(
            f"{fmt_duration(value):>10}  "
            f"{class_name}.{method_name}  "
            f"(frames={count_by_key[key]}, self={fmt_duration(self_by_key[key])})"
        )


def cmd_scan(args: argparse.Namespace) -> None:
    profile = parse_profile(args.profile)
    analyses = analyze_profile(profile)
    self_by_key, inclusive_by_key, count_by_key = aggregate(analyses, args.thread)
    keywords = args.keyword or DEFAULT_KEYWORDS
    print(
        f"thread filter: {args.thread or '<all>'}; "
        "inclusive columns sum frame times and can double-count nesting"
    )
    print(
        f"{'keyword':14} {'self':>10} {'inclusive':>12} "
        f"{'keys':>5} {'frames':>7}  top self frame"
    )
    for keyword in keywords:
        needle = keyword.casefold()
        keys = [
            key
            for key in self_by_key
            if needle in (key[0] + "." + key[1]).casefold()
        ]
        self_total = sum(self_by_key[key] for key in keys)
        incl_total = sum(inclusive_by_key[key] for key in keys)
        frame_total = sum(count_by_key[key] for key in keys)
        top_key = max(keys, key=lambda key: self_by_key[key], default=None)
        top_label = (
            f"{fmt_duration(self_by_key[top_key])}  {top_key[0]}.{top_key[1]}"
            if top_key is not None
            else "-"
        )
        print(
            f"{keyword:14} {fmt_duration(self_total):>10} "
            f"{fmt_duration(incl_total):>12} "
            f"{len(keys):5} {frame_total:7}  {top_label}"
        )


def cmd_find(args: argparse.Namespace) -> None:
    profile = parse_profile(args.profile)
    analyses = analyze_profile(profile)
    if args.regex:
        try:
            pattern = re.compile(args.pattern, re.IGNORECASE)
        except re.error as error:
            raise ProfileError(f"invalid regex {args.pattern!r}: {error}") from error
        matcher = lambda text: pattern.search(text) is not None
    else:
        needle = args.pattern.casefold()
        matcher = lambda text: needle in text.casefold()

    hits: list[tuple[ThreadAnalysis, StackNode]] = []
    for analysis in analyses:
        if not matches_thread(analysis.thread.name, args.thread):
            continue
        for node in analysis.thread.nodes:
            haystack = f"{node.class_name}.{node.method_name} {node.method_desc}"
            if matcher(haystack):
                hits.append((analysis, node))
    total_hits = len(hits)
    key = (
        lambda hit: hit[0].self_ms[hit[1].index]
        if args.by == "self"
        else hit[0].inclusive_ms[hit[1].index]
    )
    hits.sort(key=key, reverse=True)
    if args.limit > 0:
        hits = hits[: args.limit]

    print(
        f"pattern: {args.pattern!r}; thread: {args.thread or '<all>'}; "
        f"hits: {total_hits}; shown: {len(hits)}; sort: {args.by}"
    )
    for analysis, node in hits:
        thread = analysis.thread
        print(
            f"\n### {thread.name}  node[{node.index}] {node_label(node)}  "
            f"incl={fmt_duration(analysis.inclusive_ms[node.index])} "
            f"self={fmt_duration(analysis.self_ms[node.index])}"
        )
        if node.line is not None:
            print(f"line: {node.line}  parent-line: {node.parent_line}")
        if node.method_desc:
            print(f"desc: {node.method_desc}")
        if args.times:
            print(f"times: {fmt_times(node.times_ms)}")
        if args.ancestors:
            chain = ancestor_chain(thread, node.index)
            print("ancestors:")
            for depth, index in enumerate(chain):
                ancestor = thread.nodes[index]
                print(
                    "  " * depth
                    + f"[{index}] {node_label(ancestor)} "
                    f"incl={fmt_duration(analysis.inclusive_ms[index])} "
                    f"self={fmt_duration(analysis.self_ms[index])}"
                )
        if args.children > 0:
            print("children:")
            for child in node.children[: args.children]:
                child_node = thread.nodes[child]
                print(
                    f"  [{child}] {node_label(child_node)} "
                    f"incl={fmt_duration(analysis.inclusive_ms[child])} "
                    f"self={fmt_duration(analysis.self_ms[child])}"
                )


def cmd_tree(args: argparse.Namespace) -> None:
    profile = parse_profile(args.profile)
    analyses = analyze_profile(profile)
    matching = [
        analysis
        for analysis in analyses
        if matches_thread(analysis.thread.name, args.thread)
    ]
    if not matching:
        names = ", ".join(analysis.thread.name for analysis in analyses[:20])
        raise ProfileError(f"no thread matches {args.thread!r}; examples: {names}")
    analysis = max(matching, key=lambda item: item.total_thread_ms)
    if len(matching) > 1:
        print(
            f"note: {len(matching)} threads match; using "
            f"{analysis.thread.name!r} (largest total time)"
        )

    thread = analysis.thread
    roots = [args.root] if args.root is not None else list(thread.roots)
    print(
        f"thread: {thread.name}  nodes={len(thread.nodes)}  roots={roots}  "
        f"depth<={args.depth}  limit={args.limit}"
    )
    budget = [args.limit]

    def walk(index: int, depth: int) -> None:
        if budget[0] <= 0:
            return
        budget[0] -= 1
        node = thread.nodes[index]
        suffix = "/..." if depth >= args.depth and node.children else ""
        print(
            "  " * depth
            + f"[{index}] {node_label(node)} "
            f"incl={fmt_duration(analysis.inclusive_ms[index])} "
            f"self={fmt_duration(analysis.self_ms[index])}"
            f"{suffix}"
        )
        if depth >= args.depth:
            return
        for child in node.children:
            walk(child, depth + 1)

    for root in roots:
        if root < 0 or root >= len(thread.nodes):
            raise ProfileError(f"root index {root} is out of range")
        print()
        walk(root, 0)
    if budget[0] <= 0:
        print(f"\n... output truncated at {args.limit} nodes")


def looks_like_message(value: bytes) -> list[Field] | None:
    if len(value) < 2:
        return None
    try:
        fields = parse_fields(value)
    except ProfileError:
        return None
    if not fields or fields[0].number > 32:
        return None
    try:
        text = value.decode("utf-8")
    except UnicodeDecodeError:
        return fields
    if all(character.isprintable() or character in "\r\n\t" for character in text):
        return None
    return fields


def dump_fields(fields: Sequence[Field], depth: int, max_depth: int, path: str, max_items: int) -> None:
    for position, field in enumerate(fields[:max_items]):
        prefix = "  " * depth
        field_path = f"{path}.{field.number}"
        if field.wire_type == 0:
            print(f"{prefix}{field_path}: varint {field.value}")
        elif field.wire_type == 1:
            assert isinstance(field.value, bytes)
            number = struct.unpack("<d", field.value)[0]
            print(f"{prefix}{field_path}: fixed64 {number:.6g} / {field.value.hex()}")
        elif field.wire_type == 5:
            assert isinstance(field.value, bytes)
            number = struct.unpack("<f", field.value)[0]
            print(f"{prefix}{field_path}: fixed32 {number:.6g} / {field.value.hex()}")
        else:
            assert isinstance(field.value, bytes)
            nested = looks_like_message(field.value) if depth < max_depth else None
            try:
                text = field.value.decode("utf-8")
                printable = all(
                    character.isprintable() or character in "\r\n\t" for character in text
                )
            except UnicodeDecodeError:
                printable = False
            if nested is not None:
                print(f"{prefix}{field_path}: message len={len(field.value)}")
                dump_fields(nested, depth + 1, max_depth, field_path, max_items)
            elif printable:
                preview = text[:120].encode("unicode_escape").decode("ascii")
                print(
                    f"{prefix}{field_path}: str len={len(field.value)} "
                    f"{preview!r}"
                )
            else:
                preview = field.value[:32].hex()
                print(f"{prefix}{field_path}: bytes len={len(field.value)} {preview}")
    if len(fields) > max_items:
        print(f"{'  ' * depth}... {len(fields) - max_items} more fields")


def cmd_dump(args: argparse.Namespace) -> None:
    data = args.profile.read_bytes()
    fields = parse_fields(data)
    if args.node is not None and not args.thread:
        raise ProfileError("--node requires --thread")
    depth = args.depth if args.depth is not None else (2 if args.thread else 1)

    if not args.thread:
        print(f"top-level fields: {len(fields)}")
        dump_fields(fields, 0, depth, "$", args.max_items)
        return

    thread_field = None
    thread_position = -1
    thread_fields: list[Field] = []
    for position, candidate in enumerate(all_fields(fields, 2)):
        assert isinstance(candidate.value, bytes)
        candidate_fields = parse_fields(candidate.value)
        name = text_field(candidate_fields, 1, f"thread[{position}]")
        if matches_thread(name, args.thread):
            thread_field = candidate
            thread_position = position
            thread_fields = candidate_fields
            break
    if thread_field is None:
        raise ProfileError(f"no thread matches {args.thread!r}")

    thread_path = f"$.2[{thread_position}]"
    if args.node is None:
        thread_name = text_field(thread_fields, 1, f"thread[{thread_position}]")
        print(f"{thread_path}: {thread_name} ({len(thread_fields)} fields)")
        dump_fields(thread_fields, 0, depth, thread_path, args.max_items)
        return

    node_fields = all_fields(thread_fields, 3)
    if args.node < 0 or args.node >= len(node_fields):
        raise ProfileError(
            f"node index {args.node} is out of range (0..{len(node_fields) - 1})"
        )
    node_raw = node_fields[args.node]
    assert isinstance(node_raw.value, bytes)
    node_path = f"{thread_path}.3[{args.node}]"
    print(f"{node_path}: {len(node_raw.value)} bytes")
    dump_fields(parse_fields(node_raw.value), 0, depth, node_path, args.max_items)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Read spark SamplerData (.sparkprofile) without external dependencies."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    summary = subparsers.add_parser("summary", help="metadata, thread/node counts, top self time")
    summary.add_argument("profile", type=Path)
    summary.add_argument("--top", type=int, default=25)
    summary.set_defaults(func=cmd_summary)

    threads = subparsers.add_parser("threads", help="per-thread totals and top self frame")
    threads.add_argument("profile", type=Path)
    threads.add_argument("--thread", help="case-insensitive thread-name substring")
    threads.add_argument("--limit", type=int, default=50, help="0 means all")
    threads.set_defaults(func=cmd_threads)

    top = subparsers.add_parser("top", help="aggregate hottest frames by self or inclusive time")
    top.add_argument("profile", type=Path)
    top.add_argument("--thread", help="case-insensitive thread-name substring")
    top.add_argument("--by", choices=("self", "inclusive"), default="self")
    top.add_argument("--limit", type=int, default=40)
    top.set_defaults(func=cmd_top)

    scan = subparsers.add_parser("scan", help="keyword scan across class and method names")
    scan.add_argument("profile", type=Path)
    scan.add_argument("--thread", help="case-insensitive thread-name substring")
    scan.add_argument(
        "--keyword",
        action="append",
        help="keyword to scan; repeatable; defaults to Crema/Minecraft module names",
    )
    scan.set_defaults(func=cmd_scan)

    find = subparsers.add_parser("find", help="find frames, ancestors, and immediate children")
    find.add_argument("profile", type=Path)
    find.add_argument("pattern", help="case-insensitive substring, or regex with --regex")
    find.add_argument("--regex", action="store_true")
    find.add_argument("--thread", help="case-insensitive thread-name substring")
    find.add_argument("--by", choices=("self", "inclusive"), default="inclusive")
    find.add_argument("--limit", type=int, default=20, help="0 means all")
    find.add_argument("--children", type=int, default=8)
    find.add_argument("--ancestors", action="store_true")
    find.add_argument("--times", action="store_true", help="show per-window times")
    find.set_defaults(func=cmd_find)

    tree = subparsers.add_parser("tree", help="print a thread stack tree")
    tree.add_argument("profile", type=Path)
    tree.add_argument("--thread", required=True, help="case-insensitive thread-name substring")
    tree.add_argument("--depth", type=int, default=12)
    tree.add_argument("--limit", type=int, default=200)
    tree.add_argument("--root", type=int, help="specific root node index")
    tree.set_defaults(func=cmd_tree)

    dump = subparsers.add_parser("dump", help="raw protobuf field dump for schema checks")
    dump.add_argument("profile", type=Path)
    dump.add_argument("--thread", help="dump one thread message by name substring")
    dump.add_argument("--node", type=int, help="with --thread, dump one node by index")
    dump.add_argument(
        "--depth",
        type=int,
        help="recursion depth; defaults to 1 (top-level) or 2 with --thread",
    )
    dump.add_argument("--max-items", type=int, default=30)
    dump.set_defaults(func=cmd_dump)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except (OSError, ProfileError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
