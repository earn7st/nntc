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



def check_stage_a(exe, root):
    from astc_refine_benchmark import verify_ktx
    outputs = {}
    for mode in ("legacy", "baseline", "a"):
        folder = root / mode
        cmd = [exe, str(Path(__file__).with_name("tiny.png").resolve()), "--backend", "cuda",
               "--c0", "4", "--c1", "4", "--l0", "astc", "--astc-block", "6",
               "--bc-refine", "2", "--bc-outer", "0", "--astc-refine", mode,
               "--astc-report", str(folder/"report.json"), "-o", folder.as_posix()+"/", "--quiet"]
        if mode != "legacy":
            cmd.extend(["--astc-block1", "4"])
        subprocess.run(cmd, check=True)
        meta = json.loads((folder/"tiny_nntc.json").read_text())
        stages = json.loads((folder/"report.json").read_text())["stages"]
        assert stages[-1]["stage"] == mode
        verify_ktx(folder, meta["textures"][0], 6)
        if mode != "legacy":
            verify_ktx(folder, meta["textures"][1], 4)
        outputs[mode] = (folder, meta, stages)
    legacy, baseline, a = [outputs[k] for k in ("legacy", "baseline", "a")]
    assert legacy[1]["decoder"] == baseline[1]["decoder"] != a[1]["decoder"]
    assert baseline[1]["textures"] == a[1]["textures"]
    for tex in a[1]["textures"]:
        assert (a[0]/tex["file"]).read_bytes() == (baseline[0]/tex["file"]).read_bytes()
    assert legacy[2] == a[2][:1] and baseline[2] == a[2][:2]
    assert a[2][-1]["objective"] <= baseline[2][-1]["objective"] + 1e-10
    for iters in (1, 3):
        folder = root / f"b{iters}"
        bcmd = cmd.copy()
        bcmd[bcmd.index("--astc-refine")+1] = "b"
        bcmd[bcmd.index("--astc-report")+1] = str(folder/"report.json")
        bcmd[bcmd.index("-o")+1] = folder.as_posix()+"/"
        subprocess.run(bcmd + ["--astc-b-iters", str(iters), "--astc-refine-rounds", "2"], check=True)
        stages = json.loads((folder/"report.json").read_text())["stages"]
        assert stages[:3] == a[2] and stages[-1]["stage"] == "b"
        assert all(y["objective"] <= x["objective"] for x, y in zip(stages[2:], stages[3:]))
        assert stages[-1]["objective"] < a[2][-1]["objective"]
        assert (folder/"tiny_lat1.ktx").read_bytes() == (a[0]/"tiny_lat1.ktx").read_bytes()
        assert (folder/"tiny_lat0.ktx").read_bytes() != (a[0]/"tiny_lat0.ktx").read_bytes()
    # Independent runs establish that the B3 control did not change the C seed.
    for compare in (False, True):
        out = root / ("compare" if compare else "joint")
        ccmd = bcmd.copy()
        ccmd[ccmd.index("--astc-refine")+1] = "c"
        ccmd[ccmd.index("--astc-report")+1] = str(out/"report.json")
        ccmd[ccmd.index("-o")+1] = out.as_posix()+"/"
        subprocess.run(ccmd + (["--astc-compare-b3"] if compare else []), check=True)
        metrics = json.loads((out/"report.json").read_text())["stages"]
        assert metrics[-1]["stage"] == "c"
        assert metrics[-1]["objective"] < metrics[3]["objective"]
        assert (out/"tiny_lat1.ktx").read_bytes() != (a[0]/"tiny_lat1.ktx").read_bytes()
        if compare:
            assert metrics[4]["stage"] == "b3"
            for key in ("centre", "sampled", "objective", "texture_psnr_by_mip"):
                assert metrics[4][key] == stages[-1][key]
            for file in ("tiny_lat0.ktx", "tiny_lat1.ktx", "tiny_nntc.json"):
                assert (out/file).read_bytes() == (root/"joint"/file).read_bytes()
    print("Stage C: B3 cross-check, independent C payloads and L1 updates passed")
    print("Stage B: frozen L1, updated L0, one and three iterations passed")
    print("Stage A: independent modes, mixed block sizes and frozen ASTC bytes passed")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("encoder", type=Path)
    parser.add_argument("--cuda", action="store_true")
    args = parser.parse_args()
    exe = str(args.encoder.resolve())
    with tempfile.TemporaryDirectory() as temp:
        if args.cuda:
            check_stage_a(exe, Path(temp))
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
