from pathlib import Path
from typing import Any

from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer


def get_special_token_ids(tokenizer: Tokenizer) -> tuple[int, int, int]:

	"""
	Extract the integer IDs for [SOS], [EOS], and [PAD] tokens.
	"""

	sos_id = tokenizer.token_to_id("[SOS]")
	eos_id = tokenizer.token_to_id("[EOS]")
	pad_id = tokenizer.token_to_id("[PAD]")

	if sos_id is None or eos_id is None or pad_id is None:
		raise ValueError("Tokenizer is missing required special tokens: [SOS], [EOS], [PAD]")

	return sos_id, eos_id, pad_id


def get_tokenizer_path(config: dict[str, Any]) -> Path:

	"""
	Resolve the shared bilingual tokenizer file path from `config`.
	"""

	return Path(
		str(config["tokenizer_file"]).format(
			src=config["lang_src"],
			tgt=config["lang_tgt"],
			vocab_size=config.get("vocab_size", 32000),
		)
	)


def get_all_sentences(dataset: Any, languages: tuple[str, ...]):

	"""
	Return an iterator over all sentences in the dataset across the specified languages.
	"""

	for item in dataset:
		for language in languages:
			yield str(item["translation"][language])


def load_tokenizer(config: dict[str, Any]) -> Tokenizer:

	"""
	Load an existing shared BPE tokenizer from disk.
	"""

	tokenizer_path = get_tokenizer_path(config)
	if not tokenizer_path.exists():
		raise FileNotFoundError(f"Tokenizer not found at {tokenizer_path}")

	print(f"Loading tokenizer from file: {tokenizer_path}...")
	return Tokenizer.from_file(str(tokenizer_path))


def get_tokenizer(
	config: dict[str, Any],
	dataset: Any,
) -> Tokenizer:

	"""
	Load or train a shared bilingual BPE tokenizer for the configured language pair.
	"""

	tokenizer_path = get_tokenizer_path(config)

	if not tokenizer_path.exists():
		lang_src = config["lang_src"]
		lang_tgt = config["lang_tgt"]
		vocab_size = int(config.get("vocab_size", 32000))

		print(
			f"Training shared tokenizer for {lang_src}-{lang_tgt} "
			f"(vocab_size={vocab_size})..."
		)

		# Original paper used a shared BPE vocabulary across source and target languages.
		tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
		tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
		tokenizer.decoder = ByteLevelDecoder()

		trainer = BpeTrainer(
			vocab_size=vocab_size,
			special_tokens=["[UNK]", "[PAD]", "[SOS]", "[EOS]"],
			min_frequency=2,
		)

		tokenizer.train_from_iterator(
			get_all_sentences(dataset, (lang_src, lang_tgt)),
			trainer=trainer,
			length=len(dataset) * 2,
		)

		tokenizer.save(str(tokenizer_path))

	else:
		print(f"Loading tokenizer from file: {tokenizer_path}...")
		tokenizer = Tokenizer.from_file(str(tokenizer_path))

	return tokenizer
