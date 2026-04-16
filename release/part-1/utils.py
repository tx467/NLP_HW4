import datasets
from datasets import load_dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification
from torch.optim import AdamW
from transformers import get_scheduler
import torch
from tqdm.auto import tqdm
import evaluate
import random
import argparse
from nltk.corpus import wordnet
from nltk import word_tokenize
from nltk.tokenize.treebank import TreebankWordDetokenizer

random.seed(0)


def example_transform(example):
    example["text"] = example["text"].lower()
    return example


### Rough guidelines --- typos
# For typos, you can try to simulate nearest keys on the QWERTY keyboard for some of the letter (e.g. vowels)
# You can randomly select each word with some fixed probability, and replace random letters in that word with one of the
# nearest keys on the keyboard. You can vary the random probablity or which letters to use to achieve the desired accuracy.


### Rough guidelines --- synonym replacement
# For synonyms, use can rely on wordnet (already imported here). Wordnet (https://www.nltk.org/howto/wordnet.html) includes
# something called synsets (which stands for synonymous words) and for each of them, lemmas() should give you a possible synonym word.
# You can randomly select each word with some fixed probability to replace by a synonym.


KEYBOARD_NEIGHBORS = {
    'a': 'qwsz', 'b': 'vghn', 'c': 'xdfv', 'd': 'serfcx', 'e': 'wsdr',
    'f': 'drtgvc', 'g': 'ftyhbv', 'h': 'gyujnb', 'i': 'ujko', 'j': 'huiknm',
    'k': 'jiolm', 'l': 'kop', 'm': 'njk', 'n': 'bhjm', 'o': 'iklp',
    'p': 'ol', 'q': 'wa', 'r': 'edft', 's': 'awedxz', 't': 'rfgy',
    'u': 'yhji', 'v': 'cfgb', 'w': 'qase', 'x': 'zsdc', 'y': 'tghu',
    'z': 'asx',
}

SYNONYM_PROB = 0.20
TYPO_PROB = 0.15


def _get_synonym(word):
    syns = wordnet.synsets(word)
    candidates = set()
    for syn in syns:
        for lemma in syn.lemmas():
            name = lemma.name().replace('_', ' ')
            if name.lower() != word.lower() and ' ' not in name:
                candidates.add(name)
    if candidates:
        return random.choice(list(candidates))
    return word


def _introduce_typo(word):
    if len(word) < 2:
        return word
    idx = random.randint(0, len(word) - 1)
    ch = word[idx].lower()
    if ch in KEYBOARD_NEIGHBORS:
        new_ch = random.choice(KEYBOARD_NEIGHBORS[ch])
        if word[idx].isupper():
            new_ch = new_ch.upper()
        return word[:idx] + new_ch + word[idx + 1:]
    return word


def custom_transform(example):
    ################################
    ##### YOUR CODE BEGINGS HERE ###

    text = example["text"]
    tokens = word_tokenize(text)
    new_tokens = []
    for tok in tokens:
        if tok.isalpha() and len(tok) > 2:
            r = random.random()
            if r < SYNONYM_PROB:
                new_tokens.append(_get_synonym(tok))
            elif r < SYNONYM_PROB + TYPO_PROB:
                new_tokens.append(_introduce_typo(tok))
            else:
                new_tokens.append(tok)
        else:
            new_tokens.append(tok)
    example["text"] = TreebankWordDetokenizer().detokenize(new_tokens)

    ##### YOUR CODE ENDS HERE ######

    return example
