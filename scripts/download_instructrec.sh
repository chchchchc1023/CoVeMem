#!/bin/bash
set -euo pipefail

OUTPUT_DIR="${1:-data/instructrec}"
command -v gdown >/dev/null 2>&1 || {
  echo "gdown is required: pip install gdown" >&2
  exit 1
}
mkdir -p "$OUTPUT_DIR"

download() {
  local file_id="$1"
  local filename="$2"
  gdown --continue "https://drive.google.com/uc?id=${file_id}" \
    -O "$OUTPUT_DIR/$filename"
}

download 1ToCta9eTNP4DAPfjeApjnTVsVrVSwlX4 booksAll_recagent.pkl
download 1hOq2RqJnMxLDGYtK0lsxIHvwX9xjr0dt combined_books_asin_mapping.csv
download 12LmAGXiYjAeNvL8YOre1El2vxTv6RCMU movietvAll_recagent.pkl
download 1cwNoSDJURGRy0dA3RmbaSsv74hv5AIe8 combined_movietv_asin_mapping.csv
download 17xc-hecSjVtE2iorJG4DvlMwDnrJyX1O readsAll_recagent.pkl
download 1b8EdIqu68t3jThKHrcMnO7s5DpFOgcS6 combined_reads_asin_mapping.csv
download 1D_03GHRh96S2JF-7iP04z3D2l_WM0lfC yelpAll_recagent.pkl
download 1wSNFmfsC9_5sh7knxo4hhN6QG5tM2qYU combined_yelp_asin_mapping.csv
