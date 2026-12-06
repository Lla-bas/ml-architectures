from pathlib import Path

import torch
from tokenizers import Tokenizer

from .checkpoint import get_best_checkpoint
from .config import get_config
from .lightning_module import LitTransformer
from .tokenizer import get_special_token_ids, load_tokenizer


def translate(
	model: LitTransformer,
	text: str,
	tokenizer: Tokenizer,
	device: torch.device,
) -> str:

	"""
	Translate a single source sentence into the target language.

	1. Tokenizes and truncates the input so [SOS] + tokens + [EOS] fits within seq_len.
	2. Builds the encoder input (1, src_len) and attention mask (1, 1, 1, src_len)
	   without unnecessary fixed padding.
	3. Runs greedy_decode and decodes the generated token IDs to text.
	"""

	seq_len = int(model.config["seq_len"])
	sos_id, eos_id, pad_id = get_special_token_ids(tokenizer)

	# Encode and reserve 2 positions for [SOS] and [EOS]
	tokens = tokenizer.encode(text).ids[: seq_len - 2]

	# Build batch-of-1 encoder input: (1, src_len)
	encoder_input = torch.tensor(
		[sos_id, *tokens, eos_id],
		dtype=torch.int64,
		device=device,
	).unsqueeze(0)

	# Attention mask
	encoder_mask = (encoder_input != pad_id).unsqueeze(1).unsqueeze(1).int()

	# Generate target token IDs and decode back to a string
	pred_ids = model.greedy_decode(encoder_input, encoder_mask, max_len=seq_len)
	return tokenizer.decode(pred_ids.detach().cpu().tolist())


def infer() -> None:

	"""
	1. Loads the best saved checkpoint and shared bilingual tokenizer.
	2. Runs interactive CLI translating user input sentences.
	"""

	cfg = get_config()
	checkpoint = get_best_checkpoint(Path(cfg["checkpoint_dir"]))
	print(f"Loading checkpoint: {checkpoint}")

	# Load the saved shared BPE tokenizer
	tokenizer = load_tokenizer(cfg)

	# Load Lightning checkpoint weights
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

	model = (
		LitTransformer.load_from_checkpoint(
			checkpoint,
			tokenizer=tokenizer,
			map_location=device,
		)
		.to(device)
		.eval() # disable dropout
	)

	print(
		f"Interactive translation ({cfg['lang_src']} -> {cfg['lang_tgt']}). "
		"Type 'quit' to exit."
	)
	while True:
		try:
			text = input("> ").strip()
		except (EOFError, KeyboardInterrupt):
			print()
			break

		if not text:
			continue
		if text.lower() in {"quit", "exit", "q"}:
			break

		translation = translate(model, text, tokenizer, device)
		print(f"-> {translation}")


if __name__ == "__main__":
	infer()
