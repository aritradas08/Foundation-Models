#!/usr/bin/env bash
# Compile the 3 standalone TikZ architecture & NPLM diagrams via tectonic + fontspec,
# generate crisp PNG previews, and distribute PDFs/PNGs to figures_v3, paper/images, and overleaf_6aed/images.
set -euo pipefail

cd "$(dirname "$0")"
export SOURCE_DATE_EPOCH=1763596800
export TECTONIC_CACHE_DIR="${TECTONIC_CACHE_DIR:-/pscratch/sd/d/danieltm/tectonic_cache}"
mkdir -p "$TECTONIC_CACHE_DIR"

PYTHON_BIN="${PYTHON_BIN:-/global/common/software/nersc9/pytorch/2.13.0/bin/python}"
TECTONIC_BIN="${TECTONIC_BIN:-/global/homes/d/danieltm/.pixi/bin/tectonic}"

FIG_DIR="${1:-/pscratch/sd/d/danieltm/fm_sprint_v3/results/figures_v3}"
PAPER_IMG_DIR="${2:-/pscratch/sd/d/danieltm/fm_sprint_v3/Foundation-Models/paper/images}"
OVERLEAF_IMG_DIR="${3:-/pscratch/sd/d/danieltm/fm_sprint_v3/overleaf_6aed/images}"

mkdir -p "$FIG_DIR" "$PAPER_IMG_DIR" "$OVERLEAF_IMG_DIR"

"$PYTHON_BIN" make_fm_icons.py fm_icons.tex

for stem in fig_colliderml_pipeline fig_pretraining_infographic fig_nplm_infographic; do
  echo "[build_diagrams] Compiling ${stem}.tex ..."
  "$TECTONIC_BIN" -X compile "${stem}.tex" >/dev/null
  if command -v pdftoppm >/dev/null 2>&1; then
    pdftoppm -png -r 240 -singlefile "${stem}.pdf" "${stem}"
  elif command -v gs >/dev/null 2>&1; then
    gs -q -dNOPAUSE -dBATCH -sDEVICE=pngalpha -r240 -sOutputFile="${stem}.png" "${stem}.pdf"
  fi
  cp -f "${stem}.pdf" "$FIG_DIR/${stem}.pdf"
  cp -f "${stem}.pdf" "$PAPER_IMG_DIR/${stem}.pdf"
  cp -f "${stem}.pdf" "$OVERLEAF_IMG_DIR/${stem}.pdf"
  if [[ -f "${stem}.png" ]]; then
    cp -f "${stem}.png" "$FIG_DIR/${stem}.png"
    cp -f "${stem}.png" "$PAPER_IMG_DIR/${stem}.png"
  fi
done

echo "[build_diagrams] All 3 diagrams compiled and distributed."
