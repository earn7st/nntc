"""CUDA C4/4 Stage A/B/C benchmark. Run from the nntc repository root."""
import argparse
import csv
import json
import math
from pathlib import Path
import struct
import subprocess

MATERIALS = ["m1_m4", "pavingstones141_1k"]


def verify_ktx(path, tex, side):
    data = (path / tex["file"]).read_bytes()
    assert data[:12] == b"\xabKTX 11\xbb\r\n\x1a\n"
    header = struct.unpack_from("<13I", data, 12)
    assert header[4] == {4: 0x93B0, 6: 0x93B4, 8: 0x93B7}[side]
    assert header[6:8] == (tex["width"], tex["height"])
    assert header[11] == len(tex["mip_sizes"]) == tex["mip_count"]
    offset = 64
    for w, h in tex["mip_sizes"]:
        size, = struct.unpack_from("<I", data, offset)
        assert size == 16 * ((w+side-1)//side) * ((h+side-1)//side)
        offset += 4 + size
    assert offset == len(data)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--encoder", type=Path, default=Path("build/Release/nntc_encode.exe"))
    p.add_argument("--out", type=Path, default=Path("out/astc_refinement"))
    p.add_argument("--materials", choices=["all"] + MATERIALS, default="all")
    p.add_argument("--backend", choices=["cuda"], default="cuda")
    p.add_argument("--blocks", nargs="+", type=int, choices=[4, 6, 8], default=[4, 6, 8])
    p.add_argument("--mode", choices=["legacy", "baseline", "a", "b", "c"], default="a")
    p.add_argument("--collect", action="store_true", help="only summarize existing runs")
    args = p.parse_args()
    summary, detail = [], []
    names = ["legacy", "baseline", "a", "b"]
    joint = args.mode == "c"
    names = ["legacy", "baseline", "a", "b1", "b3", "c"] if joint else names[:names.index(args.mode)+1]
    report = ["# ASTC refinement PSNR", "",
              "CUDA C4/4, k=4, full mip chain, BC refine 2, after 0, outer 0. "
              "Legacy uses RGBA8 L1. Baseline compresses L1 with the same block size as L0. "
              "A refits only decoder weights and biases. "
              "B freezes L1 and runs two L0 block sweeps followed by a decoder refit (one iteration). Values are dB on mip 0.", ""]
    tables = {"centre": [], "sampled": []}
    if joint:
        tables["encode_seconds"] = []
        report += ["B3 runs two more L0 iterations after B1. C starts at the same B1 and runs two "
                   "L1 then L0 then decoder iterations. Each plane gets two block sweeps.",
                   "Seconds are cumulative wall times from source image loading, including optimization and "
                   "physical block checks. Intermediate PSNR reporting, the alternate branch, checkpoint "
                   "restoration between branches and final file export are excluded. One run per case.", ""]
    for mat in MATERIALS if args.materials == "all" else [args.materials]:
        src = Path("examples") / (mat + "_source_material.json")
        inputs = json.loads(src.read_text(encoding="utf-8"))
        for side in args.blocks:
            path = args.out / mat / f"astc{side}"
            path.mkdir(parents=True, exist_ok=True)
            if not args.collect:
                cmd = [args.encoder.resolve(), src, "--backend", args.backend, "--c0", "4", "--c1", "4",
                       "--l0", "astc", "--astc-block", str(side), "--bc-refine", "2", "--bc-refine-after", "0",
                       "--bc-outer", "0", "--mips", "1", "--k", "4", "--astc-refine", args.mode,
                       "--astc-report", path/"report.json", "-o", path.as_posix()+"/"]
                if joint:
                    cmd += ["--astc-compare-b3", "--astc-b-iters", "1", "--astc-c-iters", "2",
                            "--astc-refine-rounds", "2"]
                with (path/"run.log").open("w") as log:
                    subprocess.run(cmd, stdout=log, check=True)
            data = json.loads((path/"report.json").read_text())
            stages = data["stages"]
            if joint:
                assert (data["b_iters"], data["c_iters"], data["refine_rounds"]) == (1, 2, 2)
                stages = [s for s in stages if not s["stage"].startswith("c_iter_")]
                for first, last in [(1,2), (2,3), (3,4), (3,5)]:
                    assert stages[last]["objective"] <= stages[first]["objective"] + 1e-10
                    assert stages[last]["encode_seconds"] >= stages[first]["encode_seconds"] > 0
            assert [s["stage"] for s in stages] == names
            assert data["block0"] == side and data["k"] == 4
            assert data["block1"] == (0 if args.mode == "legacy" else side)
            asset = json.loads((path/(src.stem+"_nntc.json")).read_text(encoding="utf8"))
            for tex in asset["textures"][:1 if args.mode == "legacy" else 2]:
                verify_ktx(path, tex, side)
            if args.mode == "b":
                assert data["b_iters"] == 1 and data["refine_rounds"] == 2
                assert stages[3]["objective"] <= stages[2]["objective"] + 1e-10
            if args.mode in ("a", "b"):
                assert stages[2]["objective"] <= stages[1]["objective"] + 1e-10
            for s in stages:
                key = [mat, side, s["stage"]]
                assert all(math.isfinite(s[k]) for k in ["centre", "sampled", "objective"])
                summary.append(key+[s["centre"], s["sampled"], s["objective"]] + ([s["encode_seconds"]] if joint else []))
                assert len(s["texture_psnr_by_mip"]) == asset["textures"][0]["mip_count"]
                for mip, row in enumerate(s["texture_psnr_by_mip"]):
                    assert len(row) == len(inputs)
                    for t, value in zip(inputs, row):
                        detail.append(key+[mip, t["file"], value])
            for metric, table in tables.items():
                v = [s[metric] for s in stages]
                if joint:
                    v += [v[5]-v[4], v[5]-v[3]]
                if len(v) == 4:
                    v += [v[3]-v[2], v[3]-v[1], v[3]-v[0]]
                if len(v) == 3:
                    v += [v[1]-v[0], v[2]-v[1], v[2]-v[0]]
                table.append(f"| {mat} | {side}x{side} | " + " | ".join(f"{x:.5f}" for x in v)+" |")
    for metric, rows in tables.items():
        cols = ["Material", "ASTC"] + names
        if joint:
            cols += ["C − B3", "C − B1"]
        if len(names) == 4:
            cols += ["B − A", "B − Baseline", "B − Legacy"]
        if len(names) == 3:
            cols += ["Baseline − Legacy", "A − Baseline", "A − Legacy"]
        title = "Cumulative encoding time (s)" if metric == "encode_seconds" else metric.title()+" PSNR"
        report += [f"## {title}", "", "| " + " | ".join(cols) + " |",
                   "|" + "---|" * len(cols)] + rows + [""]
    report += ["Centre and sampled are floating-point base-level metrics. "
               "The CSVs use the encoder's per-texture 8-bit metric at texel centres. "
               "The solver minimizes the weighted objective across mip levels and sample sites.", ""]
    (args.out/"report.md").write_text("\n".join(report), encoding="utf8")
    for name, columns, rows in [
        ("summary", ["centre", "sampled", "objective"] + (["encode_seconds"] if joint else []), summary),
        ("texture_psnr", ["mip", "texture", "psnr"], [x for x in detail if x[3] == 0]),
        ("mip_psnr", ["mip", "texture", "psnr"], detail)]:
        with (args.out/(name+".csv")).open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["material", "side", "stage"]+columns)
            writer.writerows(rows)


if __name__ == "__main__":
    main()
