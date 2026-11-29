#!/usr/bin/env python3
"""Self-contained offline verifier for the Justin Wang Dual-Track Delivery Package.

Verifies against a stock SGLang v0.5.23 (`297e54fd10`) checkout (strictly read-only):
  1. `patches/champion_readable.diff` applies cleanly, passes `ast.parse` + `py_compile`, 0 tabs, 0 model_loader/.
  2. `patches/stacked/pr_01..pr_08.diff` apply sequentially and rebuild the same file contents as `champion_readable.diff`
     (compared by a SHA-256 over every touched file).
  3. `patches/headline_pr_under3k_loc.diff` applies cleanly on its base (`g1_n4_clean`) and has <= 3,000 gross added LOC.
  4. `patches/cut_b1_full_on_stock.diff` applies cleanly on `stock` (0 tabs, 0 model_loader/).
  5. `patches/bonus_star/bonus_star_upgrade_on_g1n4_under400kb.diff` is <= 400,000 B, max_line <= 400, 0 tabs, applies cleanly.
  6. `patches/bonus_star/bonus_star_full_compacted.diff` (and optional standalone <= 400 KB cut) apply cleanly with max_line <= 400, 0 tabs.
"""
import argparse, ast, hashlib, json, os, py_compile, shutil, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def apply_and_check(repo: str, base: str, diffs: list[Path], max_bytes: int | None = None, max_loc: int | None = None, max_line_cap: int | None = None):
    all_paths, new_paths = set(), set()
    total_bytes, total_add, max_line, tabs = 0, 0, 0, 0
    for dp in diffs:
        raw = dp.read_bytes()
        total_bytes += len(raw)
        lines = raw.decode("utf-8").splitlines()
        for i, ln in enumerate(lines):
            if ln.startswith("--- /dev/null") and i + 1 < len(lines) and lines[i + 1].startswith("+++ b/"):
                p = lines[i + 1][6:].split("\t")[0].strip()
                all_paths.add(p); new_paths.add(p)
            elif ln.startswith("+++ b/"):
                all_paths.add(ln[6:].split("\t")[0].strip())
            elif ln.startswith("+") and not ln.startswith("+++"):
                total_add += 1
                max_line = max(max_line, len(ln) - 1)
                if "\t" in ln[1:]:
                    tabs += 1
    errs = []
    if any(p.startswith("python/sglang/srt/model_loader/") for p in all_paths):
        errs.append("FORBIDDEN model_loader/ modification")
    if tabs > 0:
        errs.append(f"tabs_added={tabs} > 0")
    if max_bytes is not None and total_bytes > max_bytes:
        errs.append(f"size {total_bytes:,} B > {max_bytes:,} B")
    if max_loc is not None and total_add > max_loc:
        errs.append(f"added LOC {total_add:,} > {max_loc:,}")
    if max_line_cap is not None and max_line > max_line_cap:
        errs.append(f"max_line {max_line} > {max_line_cap}")

    mod_paths = sorted(all_paths - new_paths)
    tmp = tempfile.mkdtemp(prefix="verify_justin_")
    try:
        if mod_paths:
            inp = "".join(f"{base}:{p}\n" for p in mod_paths).encode("utf-8")
            out = subprocess.run(["git", "-C", repo, "cat-file", "--batch"], input=inp, stdout=subprocess.PIPE, check=True).stdout
            pos = 0
            for p in mod_paths:
                nl = out.index(b"\n", pos)
                hdr = out[pos:nl].decode("utf-8"); pos = nl + 1
                if hdr.endswith(" missing"):
                    continue
                sz = int(hdr.split()[2])
                dst = Path(tmp) / p
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(out[pos:pos + sz])
                pos += sz + 1
        for dp in diffs:
            if not dp.read_bytes().strip():
                continue
            r = subprocess.run(["git", "apply", "--check", str(dp)], cwd=tmp, capture_output=True, text=True)
            if r.returncode != 0:
                errs.append(f"{dp.name}: git apply --check failed: {r.stderr.strip()}"); break
            subprocess.run(["git", "apply", str(dp)], cwd=tmp, check=True, capture_output=True)
        py_ok = 0
        if not errs:
            for p in sorted(all_paths):
                if p.endswith(".py"):
                    full = Path(tmp) / p
                    ast.parse(full.read_text(encoding="utf-8"), filename=p)
                    py_compile.compile(str(full), cfile=os.path.join(tmp, "__c.pyc"), doraise=True)
                    py_ok += 1
        tree = hashlib.sha256()
        if not errs:
            for p in sorted(all_paths):
                full = Path(tmp) / p
                tree.update(p.encode("utf-8") + b"\0")
                tree.update(full.read_bytes() if full.is_file() else b"<deleted>")
        return errs, {"bytes": total_bytes, "added_loc": total_add, "files": len(all_paths), "py_ok": py_ok, "max_line": max_line, "tabs": tabs, "tree": tree.hexdigest()}
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sglang-repo", required=True, help="Path to SGLang git checkout containing stock 297e54fd10")
    ap.add_argument("--base", default="297e54fd105e974cdf401e5b4d20253a22c16f90")
    args = ap.parse_args()
    manifest = json.loads((ROOT / "MANIFEST.json").read_text(encoding="utf-8"))
    failures = 0

    checks = [
        ("champion_readable", args.base, [ROOT / "patches/champion_readable.diff"], None, None, 400),
        ("stacked_8_slices", args.base, sorted((ROOT / "patches/stacked").glob("pr_*.diff")), None, None, 400),
        ("headline_cut_b1_3k", manifest["headline_pr"]["base_sha"], [ROOT / "patches/headline_pr_under3k_loc.diff"], None, 3000, 400),
    ]
    if (ROOT / "patches/cut_b1_full_on_stock.diff").is_file():
        checks.append(("cut_b1_full_on_stock", args.base, [ROOT / "patches/cut_b1_full_on_stock.diff"], None, None, 400))
    if (ROOT / "patches/bonus_star/bonus_star_upgrade_on_g1n4_under400kb.diff").is_file():
        checks.append((
            "bonus_opt_c_under400k",
            manifest["bonus_star_upgrade_on_g1n4"]["base_sha"],
            [ROOT / "patches/bonus_star/bonus_star_upgrade_on_g1n4_under400kb.diff"],
            400000,
            None,
            400,
        ))
    if (ROOT / "patches/bonus_star/bonus_star_full_compacted.diff").is_file():
        checks.append(("bonus_full_compacted", args.base, [ROOT / "patches/bonus_star/bonus_star_full_compacted.diff"], None, None, 400))
    if (ROOT / "patches/bonus_star/bonus_star_standalone_under400kb.diff").is_file():
        checks.append(("bonus_standalone_400k", args.base, [ROOT / "patches/bonus_star/bonus_star_standalone_under400kb.diff"], 400000, None, 400))

    trees = {}
    for name, base, diffs, max_b, max_l, max_lc in checks:
        errs, st = apply_and_check(args.sglang_repo, base, diffs, max_bytes=max_b, max_loc=max_l, max_line_cap=max_lc)
        ok = "PASS" if not errs else "FAIL"
        print(f"[{ok}] {name:24s} | bytes={st['bytes']:9,d} | +LOC={st['added_loc']:6,d} | files={st['files']:3d} | py={st['py_ok']} | maxL={st['max_line']} | tabs={st['tabs']}")
        for e in errs:
            print(f"       ERROR: {e}")
        failures += bool(errs)
        trees[name] = None if errs else st["tree"]
    same = trees.get("champion_readable") is not None and trees.get("champion_readable") == trees.get("stacked_8_slices")
    print(f"[{'PASS' if same else 'FAIL'}] stacked_equals_champion  | the 8 slices rebuild the same files as champion_readable.diff")
    failures += not same
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
