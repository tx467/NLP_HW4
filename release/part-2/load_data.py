import os, random, re, string
from collections import Counter
from tqdm import tqdm
import pickle

from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

import nltk
nltk.download('punkt', quiet=True)
from transformers import T5TokenizerFast
import torch

PAD_IDX = 0
TOKENIZER_NAME = 'google-t5/t5-small'
MAX_SRC_LEN = 256
MAX_TGT_LEN = 512


class T5Dataset(Dataset):

    def __init__(self, data_folder, split):
        self.split = split
        self.tokenizer = T5TokenizerFast.from_pretrained(TOKENIZER_NAME)
        self.bos_id = self.tokenizer.convert_tokens_to_ids('<extra_id_0>')
        self.eos_id = self.tokenizer.eos_token_id
        self.process_data(data_folder, split, self.tokenizer)

    def process_data(self, data_folder, split, tokenizer):
        nl_path = os.path.join(data_folder, f'{split}.nl')
        with open(nl_path, 'r') as f:
            self.nl_lines = [line.strip() for line in f.readlines()]

        enc = tokenizer(
            self.nl_lines,
            truncation=True,
            max_length=MAX_SRC_LEN,
            padding=False,
        )
        self.encoder_ids = [torch.tensor(ids, dtype=torch.long) for ids in enc['input_ids']]
        self.encoder_masks = [torch.tensor(m, dtype=torch.long) for m in enc['attention_mask']]

        if split != 'test':
            sql_path = os.path.join(data_folder, f'{split}.sql')
            with open(sql_path, 'r') as f:
                self.sql_lines = [line.strip() for line in f.readlines()]

            dec = tokenizer(
                self.sql_lines,
                truncation=True,
                max_length=MAX_TGT_LEN - 1,
                padding=False,
            )
            self.decoder_token_ids = []
            for ids in dec['input_ids']:
                if len(ids) == 0 or ids[-1] != self.eos_id:
                    ids = ids + [self.eos_id]
                self.decoder_token_ids.append(torch.tensor(ids, dtype=torch.long))
        else:
            self.sql_lines = None
            self.decoder_token_ids = None

    def __len__(self):
        return len(self.encoder_ids)

    def __getitem__(self, idx):
        if self.split == 'test':
            return (
                self.encoder_ids[idx],
                self.encoder_masks[idx],
                torch.tensor([self.bos_id], dtype=torch.long),
            )
        target_ids = self.decoder_token_ids[idx]
        decoder_input = torch.cat([torch.tensor([self.bos_id], dtype=torch.long), target_ids[:-1]])
        decoder_target = target_ids
        initial_decoder_input = torch.tensor([self.bos_id], dtype=torch.long)
        return (
            self.encoder_ids[idx],
            self.encoder_masks[idx],
            decoder_input,
            decoder_target,
            initial_decoder_input,
        )


def _pad_batch(tensors, pad_value=PAD_IDX):
    return pad_sequence(tensors, batch_first=True, padding_value=pad_value)


def normal_collate_fn(batch):
    encoder_ids = _pad_batch([b[0] for b in batch], pad_value=PAD_IDX)
    encoder_mask = _pad_batch([b[1] for b in batch], pad_value=0)
    decoder_inputs = _pad_batch([b[2] for b in batch], pad_value=PAD_IDX)
    decoder_targets = _pad_batch([b[3] for b in batch], pad_value=PAD_IDX)
    initial_decoder_inputs = torch.stack([b[4] for b in batch], dim=0).view(-1)
    return encoder_ids, encoder_mask, decoder_inputs, decoder_targets, initial_decoder_inputs


def test_collate_fn(batch):
    encoder_ids = _pad_batch([b[0] for b in batch], pad_value=PAD_IDX)
    encoder_mask = _pad_batch([b[1] for b in batch], pad_value=0)
    initial_decoder_inputs = torch.stack([b[2] for b in batch], dim=0).view(-1)
    return encoder_ids, encoder_mask, initial_decoder_inputs


def get_dataloader(batch_size, split):
    data_folder = 'data'
    dset = T5Dataset(data_folder, split)
    shuffle = split == "train"
    collate_fn = normal_collate_fn if split != "test" else test_collate_fn

    dataloader = DataLoader(dset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)
    return dataloader


def load_t5_data(batch_size, test_batch_size):
    train_loader = get_dataloader(batch_size, "train")
    dev_loader = get_dataloader(test_batch_size, "dev")
    test_loader = get_dataloader(test_batch_size, "test")

    return train_loader, dev_loader, test_loader


def load_lines(path):
    with open(path, 'r') as f:
        lines = f.readlines()
        lines = [line.strip() for line in lines]
    return lines


def load_prompting_data(data_folder):
    train_x = load_lines(os.path.join(data_folder, 'train.nl'))
    train_y = load_lines(os.path.join(data_folder, 'train.sql'))
    dev_x = load_lines(os.path.join(data_folder, 'dev.nl'))
    dev_y = load_lines(os.path.join(data_folder, 'dev.sql'))
    test_x = load_lines(os.path.join(data_folder, 'test.nl'))
    return train_x, train_y, dev_x, dev_y, test_x
