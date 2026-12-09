#!/bin/bash
# Dataset paths and execution settings.

set -u
DS="${1:?usage: $0 <yelp|gr|mtv|books>}"

case "$DS" in
  yelp)
    NAME=instructrec-yelp;      ARMKEY=YELP;  CAP=""
    MEMORY=data/processed/instructrec-yelp/user_memory.json
    POS=late;  EVAL_BATCH=4;  ALIGN_EPOCHS=8 ;;
  gr)
    NAME=instructrec-goodreads; ARMKEY=GR;    CAP="--train-events-cap 25000"
    MEMORY=data/processed/instructrec-goodreads/user_memory.json
    POS=early; EVAL_BATCH=16; ALIGN_EPOCHS=6 ;;
  mtv)
    NAME=instructrec-movietv;   ARMKEY=MTV;   CAP="--train-events-cap 25000"
    MEMORY=data/processed/instructrec-movietv/user_memory.json
    POS=middle; EVAL_BATCH=8; ALIGN_EPOCHS=6 ;;
  books)
    NAME=instructrec-books;     ARMKEY=BOOKS; CAP="--train-events-cap 25000"
    MEMORY=data/processed/instructrec-books/user_memory.json
    POS=late;  EVAL_BATCH=8; ALIGN_EPOCHS=6 ;;
  *) echo "unknown dataset key: $DS (want yelp|gr|mtv|books)"; exit 1 ;;
esac

PHASE1=results/${NAME}_phase1.pt
ALIGNED=results/projector_aligned_${DS}_infonce.pt
ARM=results/${NAME}_reader
CONFIG=configs/covemem.yaml
MODEL="${COVEMEM_LLM:-Qwen/Qwen2.5-7B-Instruct}"
PY="${COVEMEM_PYTHON:-python}"
