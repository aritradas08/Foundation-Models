#!/usr/bin/env python3
"""
link_unchanged_v4.py: create symlinks (never copies) in a new v4 results root for the embeddings and
checkpoints that the vq6 input change does not affect (decision C, 2026-12-04):
  VQ-VAE tokeniser + poolings, ssl_tokens (all variants), supervised ze / zq / tokens, phys_handcrafted_d6,
  mult_only_d1, plus the VQ-VAE fidelity outputs.

Rules:
  - file-level links only; directories in the new root are real directories, so nothing written later in
    the new root lands in an old tree through a directory link;
  - an existing path in the new root is never replaced;
  - each item is taken from the first source root that has it (default: CFS v3 root, then pscratch v3 root);
    when both roots have it with a different size, this is printed;
  - --dry-run prints what would be linked and changes nothing.

Do NOT run the unchanged training tasks with --force in the new root: torch.save / open() on a linked
checkpoint file would write through the link into the old tree.

Usage:
  python link_unchanged_v4.py --dst /global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/results/v4_vq6_inputs --dry-run
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

SRC_DEFAULT = [
    "/global/cfs/cdirs/m4958/usr/danieltm/Side_Work/FoundationModels/results",
    "/pscratch/sd/d/danieltm/fm_sprint_v3/results",
]

UNCHANGED_EMBEDDINGS = [
    "vqvae_encoder_d128", "vqvae_code_d8", "vqvae_quant_d8",
    "ssl_tokens_d2", "ssl_tokens_d4", "ssl_tokens_d8", "ssl_tokens_d16", "ssl_tokens_d32", "ssl_tokens_d64",
    "ssl_tokens_d2_proj2", "ssl_tokens_d2_proj2_mseed", "ssl_tokens_d64_s1", "ssl_tokens_d64_s2",
    "ssl_tokens_d64_postproj",
    "supervised_ze_e2e_d64", "supervised_zq_e2e_d64", "supervised_tokens_e2e_d64",
    "phys_handcrafted_d6", "mult_only_d1",
]

UNCHANGED_CKPT_DIRS = [
    "vqvae_v3",
    "ssl_tokens_d2", "ssl_tokens_d4", "ssl_tokens_d8", "ssl_tokens_d16", "ssl_tokens_d32", "ssl_tokens_d64",
    "ssl_tokens_d2_proj2", "ssl_tokens_d2_proj2_mseed", "ssl_tokens_d64_s1", "ssl_tokens_d64_s2",
    "supervised_ze_e2e_d64", "supervised_zq_e2e_d64", "supervised_tokens_e2e_d64",
]

UNCHANGED_FIDELITY = [
    "vqvae_fidelity_v3/vqvae_fidelity_summary_v3.json",
    "vqvae_fidelity_v3/hp_v2_displaced_tail_fidelity_v3.json",
    "vqvae_fidelity_v3/vqvae_plot_arrays_v3.npz",
]

SKIP_FILE_NAMES = {"resume_ckpt.pt"}  # resume states are not needed and should never be resumed through a link


def plan_links(srcs: list[Path], dst: Path) -> tuple[list[tuple[Path, Path]], list[str]]:
    rels: list[str] = [f"embeddings_v3/{m}.npz" for m in UNCHANGED_EMBEDDINGS] + list(UNCHANGED_FIDELITY)
    for d in UNCHANGED_CKPT_DIRS:
        seen = set()
        for s in srcs:
            cd = s / "checkpoints_v3" / d
            if cd.is_dir():
                for f in sorted(cd.iterdir()):
                    if f.is_file() and not f.name.startswith(".") and f.name not in SKIP_FILE_NAMES and f.name not in seen:
                        seen.add(f.name)
                        rels.append(f"checkpoints_v3/{d}/{f.name}")
    links, notes = [], []
    for rel in rels:
        found = [s / rel for s in srcs if (s / rel).is_file()]
        if not found:
            notes.append(f"MISSING in all sources: {rel}")
            continue
        src = found[0]
        if len(found) > 1:
            sizes = {str(p): p.stat().st_size for p in found}
            if len(set(sizes.values())) > 1:
                notes.append(f"SIZE DIFFERS between sources for {rel}: {sizes} (using {src})")
        if str(src).startswith("/pscratch/"):
            notes.append(f"source on pscratch (purge risk, link may dangle later): {src}")
        links.append((src, dst / rel))
    return links, notes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dst", type=Path, required=True, help="new v4 results root")
    ap.add_argument("--src", type=Path, action="append", default=None,
                    help="v3 source root(s) in priority order (repeatable); default: CFS v3 root, then pscratch v3 root")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and change nothing")
    args = ap.parse_args()

    srcs = [Path(p) for p in (args.src or SRC_DEFAULT)]
    dst = args.dst
    if any(os.path.realpath(dst) == os.path.realpath(s) for s in srcs):
        raise SystemExit("--dst must differ from every --src")

    links, notes = plan_links(srcs, dst)
    n_new, n_exist = 0, 0
    for src, tgt in links:
        if os.path.lexists(tgt):
            n_exist += 1
            print(f"exists, left as is: {tgt}")
            continue
        n_new += 1
        print(f"{'[dry-run] ' if args.dry_run else ''}ln -s {src} {tgt}")
        if not args.dry_run:
            tgt.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(src, tgt)
    for n in notes:
        print(f"NOTE: {n}")
    print(f"{'Would create' if args.dry_run else 'Created'} {n_new} symlinks; {n_exist} targets already present; {len(notes)} notes.")


if __name__ == "__main__":
    main()
