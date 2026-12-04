from typing import Any


def get_config() -> dict[str, Any]:
	"""Return training, model, and path hyperparameters.

	- lang_src: source language code (e.g., "en")
	- lang_tgt: target language code (e.g., "it")
	- seq_len: fixed padded sequence length for encoder and decoder

	- d_model: embedding dimension
	- num_layers: number of encoder and decoder layers
	- num_heads: number of attention heads. Constraints: d_model % num_heads == 0
	- d_ff: feedforward dimension
	- dropout_rate

	- batch_size
	- num_workers
	- num_epochs
	- lr: learning rate

	- tokenizer_file
	- log_dir
	- experiment_name
	- checkpoint_dir

	"""

	# Original config (75.2M)
	# return {
	# 	"lang_src": "en",
	# 	"lang_tgt": "it",
	# 	"seq_len": 350,
	# 	"d_model": 512,
	# 	"num_layers": 6,
	# 	"num_heads": 8,
	# 	"d_ff": 2048,
	# 	"dropout_rate": 0.1,
	# 	"batch_size": 16,
	# 	"num_workers": 4,
	# 	"num_epochs": 20,
	# 	"lr": 1e-4,
	# 	"tokenizer_file": "Transformer/tokenizer_{0}.json",
	# 	"log_dir": "Transformer/logs",
	# 	"experiment_name": "transformer",
	# 	"checkpoint_dir": "Transformer/checkpoints",
	# }

	# Reduced config (22.9M)
	return {
		"lang_src": "en",
		"lang_tgt": "it",
		"seq_len": 350,
		"d_model": 256,
		"num_layers": 4,
		"num_heads": 8,
		"d_ff": 1024,
		"dropout_rate": 0.2,
		"batch_size": 32,
		"num_workers": 4,
		"num_epochs": 20,
		"lr": 1e-4,
		"tokenizer_file": "Transformer/tokenizer_{0}.json",
		"log_dir": "Transformer/logs",
		"experiment_name": "transformer",
		"checkpoint_dir": "Transformer/checkpoints",
	}
