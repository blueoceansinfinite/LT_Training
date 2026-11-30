# Learning-theory line classifier (Qwen 14B + RAG + YOLO)

## Input
`data/lines.csv` with columns: `video_id, start, end, text, behaviourism, cognitivism, constructivism`
(optional `speaker`). `start`/`end` in seconds or `mm:ss` / `hh:mm:ss`.
Videos in `data/videos/<video_id>.mp4`.

## Run order
```
pip install -r requirements.txt
python 01_build_dataset.py            # lines, context windows, 6 video-grouped folds
python 02_yolo_features.py            # one pass over videos, cached in work/yolo/
python 03_build_index.py              # embeddings for RAG

# quick trial first (one fold, 500 lines)
python 04_run_prompting.py --label constructivism --rag --yolo --folds 0 --limit 500

# full ablation per label
python 04_run_prompting.py --label <L>                 # fixed few-shot
python 04_run_prompting.py --label <L> --rag
python 04_run_prompting.py --label <L> --rag --yolo
python 06_lora_finetune.py --label <L> --fold <0..5> [--yolo]   # optional fine-tune

python 05_evaluate.py                 # F1, kappa, AUC per label x configuration
```

## Notes
- Replace `CODEBOOK` in `config.py` with your coders' exact definitions.
- Retrieval uses only lines from training-fold videos, so there is no leakage.
- The model outputs P("1"); thresholds are tuned on the other folds in `05_evaluate.py`.
- Compare `kappa` with your human inter-coder kappa: that is the realistic ceiling.
- The YOLO standing/seated rule is a crude aspect-ratio heuristic; check it on a few frames.
