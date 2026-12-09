# CoVeMem

Code for *When Memory Takes Gradients: Collaborative Vector Memory for Agentic Recommender Systems*.

## Yelp example

Download the [official InstructRec release](https://github.com/agiresearch/iAgent) into `data/instructrec/`:

```bash
pip install gdown
bash scripts/download_instructrec.sh
```

The script downloads only the eight files used by CoVeMem and skips the released `_1ads` variants. Prepare Yelp:

```bash
pip install -r requirements.txt
python scripts/convert_instructrec.py \
  --input data/instructrec/yelpAll_recagent.pkl \
  --mapping data/instructrec/combined_yelp_asin_mapping.csv \
  --output data/processed/instructrec-yelp \
  --domain yelp
```

Run the vLLM server in a separate environment:

```bash
pip install -r requirements-vllm.txt
vllm serve Qwen/Qwen2.5-7B-Instruct --served-model-name qwen
```

In the main environment, generate the Yelp profiles:

```bash
python scripts/generate_user_memory.py \
  --data-dir data/processed/instructrec-yelp \
  --output data/processed/instructrec-yelp/user_memory.json \
  --domain yelp \
  --vllm-url http://localhost:8000/v1 --model qwen
```

Run the four stages:

```bash
bash run/stage0_pretrain_lightgcn.sh yelp
bash run/stage1_align_projector.sh yelp
bash run/stage2_cotrain.sh yelp
bash run/stage3_eval_yesno.sh yelp
```
