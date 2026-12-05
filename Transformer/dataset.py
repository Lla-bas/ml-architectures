from functools import partial

import torch
from datasets.load import load_dataset
from tokenizers import Tokenizer
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset, random_split

from .tokenizer import get_tokenizer


def causal_mask(size: int):

	"""
	Builds a triangular causal mask for the decoder self-attention mechanism.
	It prevents the decoder from attending to future tokens.
	"""

	mask = torch.triu(torch.ones((1, size, size), dtype=torch.int64), diagonal=1)
	return (mask == 0).int()


def _get_special_token_ids(tokenizer: Tokenizer):

	"""
	Extracts the integer IDs for SOS, EOS, PAD tokens.
	"""

	sos_id = tokenizer.token_to_id("[SOS]")
	eos_id = tokenizer.token_to_id("[EOS]")
	pad_id = tokenizer.token_to_id("[PAD]")

	if sos_id is None or eos_id is None or pad_id is None:
		raise ValueError("Tokenizer is missing required special tokens: [SOS], [EOS], [PAD]")
	
	return sos_id, eos_id, pad_id


def collate_batch(batch, pad_id: int, full_causal_mask):

	"""
	1. Pads each tensor up to the longest sequence in the current batch (dynamic padding).
	2. Builds the attention masks for the encoder and decoder.
	3. Returns dict of padded tensors and masks, along with source and target text.
	"""

	# Dynamic padding
	encoder_input = pad_sequence(
		[item["encoder_input"] for item in batch],
		batch_first=True,
		padding_value=pad_id,
	)
	decoder_input = pad_sequence(
		[item["decoder_input"] for item in batch],
		batch_first=True,
		padding_value=pad_id,
	)
	label = pad_sequence(
		[item["label"] for item in batch],
		batch_first=True,
		padding_value=pad_id,
	)

	# Build attention masks
	tgt_len = decoder_input.size(1)
	encoder_mask = (encoder_input != pad_id).unsqueeze(1).unsqueeze(1).int()
	decoder_mask = (decoder_input != pad_id).unsqueeze(1).unsqueeze(1).int() & (
		full_causal_mask[:, :tgt_len, :tgt_len]
	)

	return {
		"encoder_input": encoder_input,
		"decoder_input": decoder_input,
		"encoder_mask": encoder_mask,
		"decoder_mask": decoder_mask,
		"label": label,
		"src_text": [item["src_text"] for item in batch],
		"tgt_text": [item["tgt_text"] for item in batch],
	}


def get_dataset(config: dict):

	"""
	1. Downloads the configured translation dataset (default: Helsinki-NLP/opus-100).
	2. Uses the built-in train/validation splits when available, or falls back to a seeded 90/10 split.
	3. Builds a shared bilingual tokenizer on the training split.
	4. Creates dataloaders for the train and validation sets.
	5. Returns the dataloaders and shared tokenizer.
	"""

	dataset_name = config.get("dataset_name", "Helsinki-NLP/opus-100")
	lang_src = config["lang_src"]
	lang_tgt = config["lang_tgt"]
	dataset_config = "-".join(sorted([lang_src, lang_tgt]))
	dataset_raw = load_dataset(dataset_name, dataset_config)

	if "validation" in dataset_raw:
		train_dataset_raw = dataset_raw["train"]
		val_dataset_raw = dataset_raw["validation"]
	else:
		# Fallback 90/10 split for single-split datasets like opus_books.
		# Fixed seed ensures reproducibility and avoids leakage on resumed runs.
		full_train = dataset_raw["train"]
		train_size = int(0.9 * len(full_train))
		val_size = len(full_train) - train_size
		generator = torch.Generator().manual_seed(config.get("seed", 42))
		train_dataset_raw, val_dataset_raw = random_split(
			full_train, [train_size, val_size], generator=generator
		)

	# Build shared bilingual tokenizer on the training split only
	tokenizer = get_tokenizer(config, train_dataset_raw)

	seq_len = config["seq_len"]
	train_dataset = BilingualDataset(
		train_dataset_raw, tokenizer, lang_src, lang_tgt, seq_len
	)
	val_dataset = BilingualDataset(
		val_dataset_raw, tokenizer, lang_src, lang_tgt, seq_len
	)

	# Build dataloaders with dynamic padding and causal masks
	collate_fn = partial(
		collate_batch,
		pad_id=train_dataset.pad_id,
		full_causal_mask=causal_mask(seq_len),
	)

	num_workers = config.get("num_workers", 4)
	train_dataloader = DataLoader(
		train_dataset,
		batch_size=config["batch_size"],
		shuffle=True,
		num_workers=num_workers,
		pin_memory=True,
		persistent_workers=num_workers > 0,
		collate_fn=collate_fn,
	)
	val_dataloader = DataLoader(
		val_dataset,
		batch_size=config["batch_size"],
		shuffle=False,
		num_workers=num_workers,
		pin_memory=True,
		persistent_workers=num_workers > 0,
		collate_fn=collate_fn,
	)

	return train_dataloader, val_dataloader, tokenizer


class BilingualDataset(Dataset):

	"""
	Wraps the raw dataset split and stores the shared bilingual tokenizer.
	"""

	def __init__(
		self,
		dataset,
		tokenizer: Tokenizer,
		src_lang: str,
		tgt_lang: str,
		seq_len: int,
	):
		super().__init__()
		self.dataset = dataset
		self.tokenizer = tokenizer
		self.src_lang = src_lang
		self.tgt_lang = tgt_lang
		self.seq_len = seq_len

		sos_id, eos_id, self.pad_id = _get_special_token_ids(tokenizer)

		# Cache special tokens for __getitem__
		self.sos_token = torch.tensor([sos_id], dtype=torch.int64)
		self.eos_token = torch.tensor([eos_id], dtype=torch.int64)

	def __len__(self):
		return len(self.dataset)

	def __getitem__(self, index: int):

		"""
		Encodes each sentence pair and truncates them so after adding
		special tokens, no pair exceeds `seq_len`.

		Returns a dict with encoder input, decoder input, label, and source/target text.
		"""

		# Get the source-target pair from the dataset
		src_target_pair = self.dataset[index]
		src_text = str(src_target_pair["translation"][self.src_lang])
		tgt_text = str(src_target_pair["translation"][self.tgt_lang])

		# Encode and truncate the source and target sentences
		enc_tokens = self.tokenizer.encode(src_text).ids[: self.seq_len - 2]
		dec_tokens = self.tokenizer.encode(tgt_text).ids[: self.seq_len - 1]

		# Add special tokens and convert to tensors
		encoder_input = torch.cat(
			[
				self.sos_token,
				torch.tensor(enc_tokens, dtype=torch.int64),
				self.eos_token,
			]
		)
		decoder_input = torch.cat(
			[
				self.sos_token,
				torch.tensor(dec_tokens, dtype=torch.int64),
			]
		)
		label = torch.cat(
			[
				torch.tensor(dec_tokens, dtype=torch.int64),
				self.eos_token,
			]
		)

		return {
			"encoder_input": encoder_input,
			"decoder_input": decoder_input,
			"label": label,
			"src_text": src_text,
			"tgt_text": tgt_text,
		}
