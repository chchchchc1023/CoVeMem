#!/bin/bash
set -euo pipefail

INSTRUCTREC_DATA_DIR="${INSTRUCTREC_DATA_DIR:-data/instructrec}"
OUTPUT_BASE_DIR="${OUTPUT_BASE_DIR:-data/processed}"
PY="${COVEMEM_PYTHON:-python}"

convert_dataset() {
  local input="$1"
  local mapping="$2"
  local output="$3"
  local domain="$4"

  "$PY" scripts/convert_instructrec.py \
    --input "$INSTRUCTREC_DATA_DIR/$input" \
    --mapping "$INSTRUCTREC_DATA_DIR/$mapping" \
    --output "$OUTPUT_BASE_DIR/$output" \
    --domain "$domain" \
    --mode full
}

convert_dataset booksAll_recagent.pkl combined_books_asin_mapping.csv instructrec-books books
convert_dataset movietvAll_recagent.pkl combined_movietv_asin_mapping.csv instructrec-movietv movietv
convert_dataset readsAll_recagent.pkl combined_reads_asin_mapping.csv instructrec-goodreads goodreads
convert_dataset yelpAll_recagent.pkl combined_yelp_asin_mapping.csv instructrec-yelp yelp
