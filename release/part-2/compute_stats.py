"""Compute Q4 data statistics for the T5 part of HW4."""
import os
from collections import Counter

from transformers import T5TokenizerFast

DATA = 'data'
TOKENIZER_NAME = 'google-t5/t5-small'


def load(split, ext):
    with open(os.path.join(DATA, f'{split}.{ext}')) as f:
        return [l.strip() for l in f]


def whitespace_stats(texts):
    lengths = [len(t.split()) for t in texts]
    vocab = set()
    for t in texts:
        vocab.update(t.split())
    return {
        'n': len(texts),
        'mean_len': sum(lengths) / max(len(lengths), 1),
        'vocab_size': len(vocab),
    }


def tokenizer_stats(texts, tokenizer):
    lengths = []
    vocab = set()
    for t in texts:
        ids = tokenizer(t, add_special_tokens=True)['input_ids']
        lengths.append(len(ids))
        vocab.update(ids)
    return {
        'n': len(texts),
        'mean_len': sum(lengths) / max(len(lengths), 1),
        'vocab_size': len(vocab),
    }


def main():
    tokenizer = T5TokenizerFast.from_pretrained(TOKENIZER_NAME)
    train_nl = load('train', 'nl')
    train_sql = load('train', 'sql')
    dev_nl = load('dev', 'nl')
    dev_sql = load('dev', 'sql')

    print("=== Before pre-processing (whitespace tokenization) ===")
    for name, data in [('train_nl', train_nl), ('train_sql', train_sql), ('dev_nl', dev_nl), ('dev_sql', dev_sql)]:
        s = whitespace_stats(data)
        print(f"{name}: n={s['n']}, mean_len={s['mean_len']:.2f}, vocab={s['vocab_size']}")

    print("\n=== After pre-processing (T5 tokenizer) ===")
    for name, data in [('train_nl', train_nl), ('train_sql', train_sql), ('dev_nl', dev_nl), ('dev_sql', dev_sql)]:
        s = tokenizer_stats(data, tokenizer)
        print(f"{name}: n={s['n']}, mean_len={s['mean_len']:.2f}, vocab={s['vocab_size']}")


if __name__ == '__main__':
    main()
