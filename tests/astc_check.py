"""Run with an ASTC-enabled nntc_encode. Uses the repository's 64x64 test image."""
import argparse
import json
from pathlib import Path
import re
import struct
import subprocess
import tempfile


def encode(executable, directory, side, channels, passes, workers, backend="cpu"):
    result = subprocess.run([
        executable, str(Path(__file__).with_name("tiny.png").resolve()), "-o", str(directory),
        "--backend", backend, "--l0", "astc", "--astc-block", str(side), "--c0", str(channels),
        "--bc-refine", str(passes), "--bc-refine-after", "0", "--bc-outer", "0",
        "--mips", "1", "-j", str(workers),
    ], capture_output=True, text=True, check=True)
    metrics = re.search(r" E ([\de.+-]+) -> ([\de.+-]+) -> ([\de.+-]+) ->", result.stdout)
    assert metrics, result.stdout
    meta = json.loads((directory / "tiny_nntc.json").read_text())
    tex = meta["textures"][0]
    assert meta["format"] == "nntc-astc-1"
    assert tex["channels_used"] == channels and tex["astc_block_size"] == side
    assert "files" not in tex
    chain = (directory / tex["file"]).read_bytes()
    assert chain[:12] == b"\xabKTX 11\xbb\r\n\x1a\n"
    header = struct.unpack_from("<13I", chain, 12)
    assert header == (0x04030201, 0, 1, 0, {4: 0x93B0, 6: 0x93B4, 8: 0x93B7}[side],
                      0x1908, tex["width"], tex["height"], 0, 0, 1, tex["mip_count"], 0)
    offset = 64
    for width, height in tex["mip_sizes"]:
        size, = struct.unpack_from("<I", chain, offset)
        assert size == 16 * ((width+side-1)//side) * ((height+side-1)//side)
        offset += 4 + size
    assert offset == len(chain)
    return float(metrics[2]), float(metrics[3]), chain


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("encoder", type=Path)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    exe = str(args.encoder.resolve())
    with tempfile.TemporaryDirectory() as temp:
        for side, channels in [(4, 1), (6, 2), (6, 3), (8, 4)]:
            directory = Path(temp) / f"b{side}c{channels}"
            initial, unchanged, seed = encode(exe, directory, side, channels, 0, 1)
            assert unchanged == initial
            baseline, refined, blocks = encode(exe, directory, side, channels, 2, 1)
            assert baseline == initial and refined < initial and blocks != seed
            assert encode(exe, directory, side, channels, 2, 4) == (baseline, refined, blocks)
            if args.cuda:
                gpu_base, gpu_refined, gpu_blocks = encode(exe, directory, side, channels, 2, 1, "cuda")
                assert gpu_refined < gpu_base
                # CPU and CUDA solve and reduce in different orders. On this fixture
                # the seed and solution objectives should nevertheless agree closely.
                assert abs(gpu_base - baseline) < baseline * 1e-4
                assert abs(gpu_refined - refined) < refined * 1e-4
                assert encode(exe, directory, side, channels, 2, 1, "cuda")[2] == gpu_blocks
            print(f"ASTC {side}x{side}, C0={channels}: E {initial:.9g} -> {refined:.9g}")


if __name__ == "__main__":
    main()
