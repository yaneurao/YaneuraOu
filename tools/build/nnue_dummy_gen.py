#!/usr/bin/env python3
# Generate a dummy nn.bin for an NNUE/SFNN architecture.

import argparse
import os
import random
import struct

from nnue_arch_common import (
    FE_END,
    NNUE_FEATURES,
    SQ_NB,
    U32_MASK,
    SfnnBucketError,
    parse_sfnn_buckets,
    sfnn_hidden1_output_dims,
    strip_nnue_arch_prefixes,
)

NNUE_FILE_VERSION = 0x7AF32F16
SFNN_HASH_VALUE = 0x3C203B32
SFNN_FEATURE_TRANSFORMER_HASH = 0x5F134AB8
SFNN_NETWORK_HASH = 0x6333718A
# `_L1DECL` / `_L1KINGPOS` / `_L1HAND` / `_L1PROGRESSN` / `_L1PAWNFILE` / `_L1PAWNRANK` (fc_0 に足す入力):
# fc_0 の後ろに、有効なものごとに (L1DECL, L1KINGPOS, L1HAND, L1PROGRESSN, L1PAWNFILE, L1PAWNRANK の順)
# magic + 入力数 + int8[入力数][fc_0 の出力数] を置き、
# 各 LayerStack の network hash をそれぞれの値で xor する (sfnn_network.h と同じ)。
# (名前, magic, 入力数, hash の xor, アーキテクチャ文字列の名前)。L1PROGRESS は入力数 N-1、xor は値 ^ N。
SFNN_L1X_GROUPS = (
    ("L1DECL", 0x4344314C, 32, 0x1DEC1A12, "L1Decl"),        # "L1DC"
    ("L1KINGPOS", 0x504B314C, 24, 0x2B9F0C47, "L1KingPos"),  # "L1KP"
    ("L1HAND", 0x4448314C, 76, 0x4A3D5E61, "L1Hand"),        # "L1HD"
    ("L1PROGRESS", 0x4750314C, None, 0x6B1F2C00, "L1Progress"),  # "L1PG"
    ("L1PAWNFILE", 0x4650314C, 18, 0x3C5A7E19, "L1PawnFile"),     # "L1PF"
    ("L1PAWNRANK", 0x5250314C, 144, 0x5D2B91E3, "L1PawnRank"),    # "L1PR"
)
SFNN_L1PROGRESS_BUCKETS = (2, 3, 4, 8, 16, 32)


def sfnn_l1x_blocks(l1x: dict):
    """有効なグループの (magic, 入力数, hash の xor, アーキテクチャ文字列の名前, 値) を並びの順に返す。"""
    for name, magic, dims, hash_xor, key in SFNN_L1X_GROUPS:
        if name not in l1x:
            continue
        if name == "L1PROGRESS":
            n = l1x[name]
            yield magic, n - 1, hash_xor ^ n, key, n
        else:
            yield magic, dims, hash_xor, key, dims
LEB128_MAGIC = b"COMPRESSED_LEB128"


def u32(value: int) -> int:
    return value & U32_MASK

def ceil_to_multiple(n: int, base: int) -> int:
    return (n + base - 1) // base * base

def feature_transformer_hash(raw_feature_hash: int, output_dimensions: int, *, sfnn: bool) -> int:
    if sfnn:
        return SFNN_FEATURE_TRANSFORMER_HASH
    return u32(raw_feature_hash ^ output_dimensions)

def input_slice_hash(output_dimensions: int, offset: int = 0) -> int:
    return u32(0xEC42E90D ^ output_dimensions ^ (offset << 10))

def affine_hash(prev_hash: int, output_dimensions: int) -> int:
    return u32((0xCC03DAE4 + output_dimensions) ^ (prev_hash >> 1) ^ u32(prev_hash << 31))

def clipped_relu_hash(prev_hash: int) -> int:
    return u32(0x538D24C7 + prev_hash)

def normal_network_hash(transformed_dims: int, first_layer_multiplier: int, hidden1: int, hidden2: int) -> int:
    h = input_slice_hash(transformed_dims * first_layer_multiplier)
    h = affine_hash(h, hidden1)
    h = clipped_relu_hash(h)
    h = affine_hash(h, hidden2)
    h = clipped_relu_hash(h)
    h = affine_hash(h, 1)
    return h

def write_u32(stream, value: int) -> None:
    stream.write(struct.pack("<I", u32(value)))

def write_i32_zeros(stream, count: int) -> None:
    stream.write(b"\x00\x00\x00\x00" * count)

def write_header(stream, hash_value: int, architecture: str) -> None:
    encoded = architecture.encode("utf-8")
    write_u32(stream, NNUE_FILE_VERSION)
    write_u32(stream, hash_value)
    write_u32(stream, len(encoded))
    stream.write(encoded)

def write_zero_bytes(stream, count: int) -> None:
    chunk = b"\x00" * min(count, 1 << 20)
    while count:
        n = min(count, len(chunk))
        stream.write(chunk[:n])
        count -= n

def write_random_small_bytes(stream, count: int, rng: random.Random, *, negative_byte: int) -> None:
    table = bytes((0, 1, negative_byte)[i % 3] for i in range(256))
    chunk_size = 1 << 20
    while count:
        n = min(count, chunk_size)
        stream.write(rng.randbytes(n).translate(table))
        count -= n

def write_int8_values(stream, count: int, rng: random.Random, mode: str) -> None:
    if mode == "zero":
        write_zero_bytes(stream, count)
    else:
        write_random_small_bytes(stream, count, rng, negative_byte=0xFF)

def _write_random_small_values(stream, count: int, rng: random.Random, patterns, *, chunk_values: int) -> None:
    # Preserve each writer's random-byte consumption and chunk boundaries.
    # 各書き込み処理の乱数消費順とチャンク境界を保ち、seedごとの生成内容を維持する。
    value_size = len(patterns[0])
    table = bytes((0, 1, 2)[i % 3] for i in range(256))
    while count:
        n = min(count, chunk_values)
        selector = rng.randbytes(n).translate(table)
        out = bytearray(n * value_size)
        for i, s in enumerate(selector):
            out[i * value_size:i * value_size + value_size] = patterns[s]
        stream.write(out)
        count -= n

def write_int16_values(stream, count: int, rng: random.Random, mode: str) -> None:
    if mode == "zero":
        write_zero_bytes(stream, count * 2)
        return

    patterns = (b"\x00\x00", b"\x01\x00", b"\xff\xff")
    _write_random_small_values(stream, count, rng, patterns, chunk_values=1 << 19)

def write_sleb128_block_small(stream, count: int, rng: random.Random, mode: str) -> None:
    if count > U32_MASK:
        raise ValueError(f"LEB128 block is too large: {count} bytes")
    stream.write(LEB128_MAGIC)
    write_u32(stream, count)
    if mode == "zero":
        write_zero_bytes(stream, count)
    else:
        write_random_small_bytes(stream, count, rng, negative_byte=0x7F)

def write_feature_transformer(stream, input_dims: int, transformed_dims: int, raw_feature_hash: int, rng: random.Random, mode: str, *, sfnn: bool) -> None:
    write_u32(stream, feature_transformer_hash(raw_feature_hash, transformed_dims if sfnn else transformed_dims * 2, sfnn=sfnn))
    if sfnn:
        write_sleb128_block_small(stream, transformed_dims, rng, "zero")
        write_sleb128_block_small(stream, transformed_dims * input_dims, rng, mode)
    else:
        write_int16_values(stream, transformed_dims, rng, "zero")
        write_int16_values(stream, transformed_dims * input_dims, rng, mode)

def write_affine_explicit(stream, input_dims: int, output_dims: int, rng: random.Random, mode: str) -> None:
    write_i32_zeros(stream, output_dims)
    write_int8_values(stream, output_dims * ceil_to_multiple(input_dims, 32), rng, mode)


def write_sfnn_network(stream, transformed_dims: int, hidden1: int, hidden2: int, rng: random.Random, mode: str, l1x: dict = None) -> None:
    l1x = l1x or {}
    network_hash = SFNN_NETWORK_HASH
    for _, _, hash_xor, _, _ in sfnn_l1x_blocks(l1x):
        network_hash ^= hash_xor
    write_u32(stream, network_hash)
    write_affine_explicit(stream, transformed_dims, sfnn_hidden1_output_dims(hidden1), rng, mode)
    for magic, dims, _, _, _ in sfnn_l1x_blocks(l1x):
        write_u32(stream, magic)
        write_u32(stream, dims)
        write_int8_values(stream, dims * sfnn_hidden1_output_dims(hidden1), rng, mode)
    write_affine_explicit(stream, hidden1 * 2, hidden2, rng, mode)
    write_affine_explicit(stream, hidden2, 1, rng, mode)

def write_progress_parameters(stream, rng: random.Random, mode: str) -> None:
    # progress.bin is headerless little-endian doubles; the loader converts to Q16.
    # progress.binはヘッダーなしのlittle-endian double列。読み込み側でQ16へ変換する。
    count = SQ_NB * FE_END
    if mode == "zero":
        write_zero_bytes(stream, count * 8)
        return

    patterns = tuple(struct.pack("<d", value / 65536.0) for value in (0, 1, -1))
    _write_random_small_values(stream, count, rng, patterns, chunk_values=1 << 18)

def parse_sfnn_layer_stack_spec(layer_stack_spec: str):
    try:
        buckets = parse_sfnn_buckets(layer_stack_spec)
    except SfnnBucketError as error:
        if error.kind == "unknown":
            message = f"unsupported SFNN layer stack token: {error.token}"
        elif error.kind == "progress_value":
            message = f"progress bucket must be progress2/3/4/8/16/32, got {error.token}"
        else:
            message = f"duplicate SFNN {error.kind} bucket in {layer_stack_spec}"
        raise ValueError(message) from None

    return buckets.layer_stacks, buckets.hand_buckets, buckets.king_buckets, buckets.progress_buckets

def write_normal_network(stream, transformed_dims: int, first_layer_multiplier: int, hidden1: int, hidden2: int, rng: random.Random, mode: str) -> None:
    write_u32(stream, normal_network_hash(transformed_dims, first_layer_multiplier, hidden1, hidden2))
    write_affine_explicit(stream, transformed_dims * first_layer_multiplier, hidden1, rng, mode)
    write_affine_explicit(stream, hidden1, hidden2, rng, mode)
    write_affine_explicit(stream, hidden2, 1, rng, mode)

def parse_arch(arch: str):
    arch = strip_nnue_arch_prefixes(arch)
    arch = arch.replace("-", "_").upper()
    parts = arch.split("_")
    if len(parts) <= 3:
        raise ValueError(f"invalid architecture: {arch}")

    if parts[0].startswith("SFNN"):
        if len(parts) < 5:
            raise ValueError(f"invalid SFNN architecture: {arch}")
        layer_stack_start = 5
        if len(parts) > 5 and parts[5].startswith("C"):
            layer_stack_start = 7
        layer_stack_tokens = parts[layer_stack_start:] if len(parts) > layer_stack_start else []
        if "EK" in layer_stack_tokens:
            raise ValueError(f"SFNN ek token was removed; use l1decl and/or l1kingpos: {arch}")
        l1x = {}
        for token in list(dict.fromkeys(layer_stack_tokens)):
            if token in ("L1DECL", "L1KINGPOS", "L1HAND", "L1PAWNFILE", "L1PAWNRANK"):
                name, value = token, True
            elif token.startswith("L1PROGRESS"):
                raw = token[len("L1PROGRESS"):]
                if not raw.isdigit() or int(raw) not in SFNN_L1PROGRESS_BUCKETS:
                    raise ValueError(f"SFNN l1progressN must be l1progress2/3/4/8/16/32: {arch}")
                name, value = "L1PROGRESS", int(raw)
            else:
                continue
            if layer_stack_tokens.count(token) > 1 or name in l1x:
                raise ValueError(f"duplicate SFNN {name.lower()} token: {arch}")
            if layer_stack_start == 7:
                raise ValueError(f"SFNN {name.lower()} does not support common+shard fc_0: {arch}")
            layer_stack_tokens = [t for t in layer_stack_tokens if t != token]
            l1x[name] = value
        if "L1PAWNFILE" in l1x and "L1PAWNRANK" in l1x:
            raise ValueError(f"SFNN l1pawnfile and l1pawnrank cannot be used together: {arch}")
        layer_stack_spec = "_".join(layer_stack_tokens)
        layer_stack_count, hand_buckets, king_buckets, progress_buckets = parse_sfnn_layer_stack_spec(layer_stack_spec)
        return {
            "arch": arch,
            "sfnn": True,
            "feature": parts[1].lower(),
            "transformed_dims": int(parts[2]),
            "hidden1": int(parts[3]),
            "hidden2": int(parts[4]),
            "layer_stacks": layer_stack_count,
            "hand_buckets": hand_buckets,
            "king_buckets": king_buckets,
            "progress_buckets": progress_buckets,
            "l1x": l1x,
            "network_name": "SFNN-1536" if parts[1].lower() == "halfkahm2" and parts[2:5] == ["1536", "15", "32"] and layer_stack_count == 9 else arch,
        }

    first_layer = parts[1].lower().split("x")
    if len(first_layer) != 2:
        raise ValueError(f"invalid NNUE first layer: {parts[1]}")
    return {
        "arch": arch,
        "sfnn": False,
        "feature": parts[0].lower(),
        "transformed_dims": int(first_layer[0]),
        "first_layer_multiplier": int(first_layer[1]),
        "hidden1": int(parts[2]),
        "hidden2": int(parts[3]),
    }

def normal_network_structure_string(transformed_dims: int, first_layer_multiplier: int, hidden1: int, hidden2: int) -> str:
    input_dims = transformed_dims * first_layer_multiplier
    s = f"InputSlice[{input_dims}(0:{input_dims})]"
    s = f"AffineTransformSparseInput[{hidden1}<-{input_dims}]({s})"
    s = f"ClippedReLU[{hidden1}]({s})"
    s = f"AffineTransform[{hidden2}<-{hidden1}]({s})"
    s = f"ClippedReLU[{hidden2}]({s})"
    s = f"AffineTransform[1<-{hidden2}]({s})"
    return s

def main() -> None:
    parser = argparse.ArgumentParser(description="Generate a dummy NNUE/SFNN nn.bin.")
    parser.add_argument("arch")
    parser.add_argument("output")
    parser.add_argument("--dummy-mode", choices=("random-small", "zero"), default="random-small")
    parser.add_argument("--dummy-seed", type=int, default=20260722)
    args = parser.parse_args()

    spec = parse_arch(args.arch)
    feature = NNUE_FEATURES.get(spec["feature"])
    if feature is None:
        raise ValueError(f"unsupported feature: {spec['feature']}")
    feature_name, feature_hash, feature_dims = feature.name, feature.hash_value, feature.dimensions

    rng = random.Random(args.dummy_seed)
    dir_name = os.path.dirname(args.output)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)

    with open(args.output, "wb") as stream:
        if spec["sfnn"]:
            architecture_string = (
                f"ModelType=SFNNWithoutPsqt;Features={feature_name}"
                f"[{feature_dims}->{spec['transformed_dims']}x2],Network={spec['network_name']}"
                f"{{LayerStack={spec['layer_stacks']}}}"
            )
            for _, _, _, key, value in sfnn_l1x_blocks(spec["l1x"]):
                architecture_string += f";{key}={value}"
            write_header(stream, SFNN_HASH_VALUE, architecture_string)
            write_feature_transformer(stream, feature_dims, spec["transformed_dims"], feature_hash, rng, args.dummy_mode, sfnn=True)
            if spec["progress_buckets"] != 1 or "L1PROGRESS" in spec["l1x"]:
                progress_path = os.path.join(dir_name, "progress.bin")
                with open(progress_path, "wb") as progress_stream:
                    write_progress_parameters(progress_stream, rng, args.dummy_mode)
                print(f"dummy progress.bin path : {progress_path}")
            for _ in range(spec["layer_stacks"]):
                write_sfnn_network(stream, spec["transformed_dims"], spec["hidden1"], spec["hidden2"], rng, args.dummy_mode, spec["l1x"])
        else:
            ft_hash = feature_transformer_hash(feature_hash, spec["transformed_dims"] * 2, sfnn=False)
            net_hash = normal_network_hash(spec["transformed_dims"], spec["first_layer_multiplier"], spec["hidden1"], spec["hidden2"])
            architecture_string = (
                f"Features={feature_name}[{feature_dims}->{spec['transformed_dims']}x2],"
                f"Network={normal_network_structure_string(spec['transformed_dims'], spec['first_layer_multiplier'], spec['hidden1'], spec['hidden2'])}"
            )
            write_header(stream, ft_hash ^ net_hash, architecture_string)
            write_feature_transformer(stream, feature_dims, spec["transformed_dims"], feature_hash, rng, args.dummy_mode, sfnn=False)
            write_normal_network(stream, spec["transformed_dims"], spec["first_layer_multiplier"], spec["hidden1"], spec["hidden2"], rng, args.dummy_mode)

    print(f"dummy nn.bin path : {args.output}")
    print(f"dummy mode        : {args.dummy_mode}")
    print(f"dummy seed        : {args.dummy_seed}")
    print(f"dummy nn.bin size : {os.path.getsize(args.output)} bytes")

if __name__ == "__main__":
    main()
