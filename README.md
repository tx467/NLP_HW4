# CSCI 2590 — HW4: Fine-tuning Language Models

Code for CSCI 2590 Assignment 4 (Spring 2026).

Part 1 fine-tunes **BERT-base-cased** on IMDB sentiment, evaluates on an
OOD transformation of the test set (synonym + typo noise), and trains an
augmented variant.

Part 2 fine-tunes **T5-small** on an ATIS text-to-SQL task and evaluates
with Record F1 / Record EM / SQL EM over a SQLite flight database.

## Layout

```
release/
├── part-1/
│   ├── main.py          # BERT train/eval + augmented training loop
│   ├── utils.py         # custom_transform (synonym + QWERTY typo)
│   └── requirements.txt
└── part-2/
    ├── train_t5.py      # T5 train / eval / test-inference
    ├── load_data.py     # T5Dataset + collate fns
    ├── t5_utils.py      # init / save / load / optim / scheduler
    ├── utils.py         # provided SQL eval utilities
    ├── evaluate.py
    ├── compute_stats.py # Q4 data-statistics helper
    └── requirements.txt
```

Model checkpoint / DB files / large outputs are git-ignored.

## Environment

```
conda create -n nlp_hw4 python=3.11 -y
conda activate nlp_hw4
pip install -r release/part-2/requirements.txt
python -c "import nltk; nltk.download('wordnet'); nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('omw-1.4')"
```

## Reproducing the results

### Part 1
```
cd release/part-1
python main.py --train --eval                                    # Q1
python main.py --eval_transformed --model_dir ./out              # Q2
python main.py --train_augmented --eval_transformed              # Q3 (augmented)
python main.py --eval --model_dir ./out_augmented                # Q3 original
```

### Part 2
```
cd release/part-2
# phase 1: lr=1e-4 warmup=1 epoch, 11 epochs
python train_t5.py --finetune --learning_rate 1e-4 --batch_size 32 \
    --test_batch_size 32 --max_n_epochs 25 --patience_epochs 5 \
    --scheduler_type linear --num_warmup_epochs 1 \
    --experiment_name experiment --max_gen_len 512

# phase 2: resume from phase-1 best, 20 more epochs, lr=5e-5
python train_t5.py --finetune --resume --learning_rate 5e-5 --batch_size 32 \
    --test_batch_size 32 --max_n_epochs 20 --patience_epochs 6 \
    --scheduler_type linear --num_warmup_epochs 0 \
    --experiment_name experiment --max_gen_len 512
```

## Final results

| Task | Metric | Value |
| --- | --- | --- |
| Q1 BERT on original test | Accuracy | 92.37% |
| Q2 BERT on transformed test | Accuracy | 86.65% (−5.72) |
| Q3 Augmented BERT on original test | Accuracy | 92.60% |
| Q3 Augmented BERT on transformed test | Accuracy | 89.52% |
| T5 fine-tuned on dev | Record F1 | 54.81% |
| T5 fine-tuned on dev | Record EM | 48.07% |
| T5 fine-tuned on dev | SQL EM | 1.50% |
