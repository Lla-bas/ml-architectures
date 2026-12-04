from pathlib import Path
from typing import Any

from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer


def get_all_sentences(dataset: Any, language: str):

	"""
		Return an iterator over all sentences in the dataset for the specified language.
	"""

	for item in dataset:
		yield str(item["translation"][language])



def get_tokenizer(
	config: dict[str, Any],
	dataset: Any,
	language: str,
) -> Tokenizer:
	
	"""
	Load or train a BPE tokenizer for the specified language.
	"""

	tokenizer_path = Path(str(config["tokenizer_file"]).format(language))

	if not tokenizer_path.exists():

		print(f"Training tokenizer for language: {language}...")

		# Original paper used both BPE and WordPiece for a fair benchmark
		# with a previous baseline, but BPE is the modern standard.
		tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
		tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
		tokenizer.decoder = ByteLevelDecoder()

		trainer = BpeTrainer(
			special_tokens=["[UNK]", "[PAD]", "[SOS]", "[EOS]"], min_frequency=2
		)

		tokenizer.train_from_iterator(
			get_all_sentences(dataset, language), trainer=trainer
		)
		
		tokenizer.save(str(tokenizer_path))

	else:
		print(f"Loading tokenizer from file: {tokenizer_path}...")
		tokenizer = Tokenizer.from_file(str(tokenizer_path))

	return tokenizer
