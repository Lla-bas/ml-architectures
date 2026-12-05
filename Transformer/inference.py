from pathlib import Path

import torch
from tokenizers import Tokenizer

from .config import get_config
from .dataset import _get_special_token_ids
from .train import LitTransformer


def get_best_checkpoint(checkpoint_dir: Path) -> Path:

	"""
	Find the best model checkpoint in `checkpoint_dir`.
	"""

	candidates = sorted(
		checkpoint_dir.glob("transformer-*.ckpt"),
		key=lambda p: float(p.stem.rsplit("=", 1)[-1]),
	)

	if candidates:
		return candidates[0]

	last_ckpt = checkpoint_dir / "last.ckpt"
	if last_ckpt.exists():
		return last_ckpt

	raise FileNotFoundError(f"No checkpoints found in {checkpoint_dir}")


def translate(
	model: LitTransformer,
	text: str,
	tokenizer_src: Tokenizer,
	tokenizer_tgt: Tokenizer,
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
	sos_id, eos_id, pad_id = _get_special_token_ids(tokenizer_src)

	# Encode and reserve 2 positions for [SOS] and [EOS]
	tokens = tokenizer_src.encode(text).ids[: seq_len - 2]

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
	return tokenizer_tgt.decode(pred_ids.detach().cpu().tolist())


def infer() -> None:

	"""
	1. Loads the best saved checkpoint and source/target tokenizers.
	2. Runs interactive CLI translating user input sentences.
	"""

	cfg = get_config()
	checkpoint = get_best_checkpoint(Path(cfg["checkpoint_dir"]))
	print(f"Loading checkpoint: {checkpoint}")

	# Load the saved source and target BPE tokenizers
	tokenizer_src = Tokenizer.from_file(
		str(Path(cfg["tokenizer_file"].format(cfg["lang_src"])))
	)
	tokenizer_tgt = Tokenizer.from_file(
		str(Path(cfg["tokenizer_file"].format(cfg["lang_tgt"])))
	)

	# Load Lightning checkpoint weights
	device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
	
	model = (
		LitTransformer.load_from_checkpoint(
			checkpoint,
			tokenizer_src=tokenizer_src,
			tokenizer_tgt=tokenizer_tgt,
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

		translation = translate(model, text, tokenizer_src, tokenizer_tgt, device)
		print(f"-> {translation}")


if __name__ == "__main__":
	infer()
