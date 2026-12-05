from typing import Any


def get_config() -> dict[str, Any]:
	"""
	Get training, model, and path hyperparameters.

	- dataset_name: HuggingFace dataset ID (e.g., "Helsinki-NLP/opus-100")
	- lang_src: source language code (e.g., "en")
	- lang_tgt: target language code (e.g., "it")
	- seq_len: max sequence length for encoder and decoder
	- vocab_size: shared bilingual BPE vocabulary size
	- share_embeddings: tie source, target, and output projection embeddings

	- d_model: embedding dimension
	- num_layers: number of encoder and decoder layers
	- num_heads: number of attention heads. Constraints: d_model % num_heads == 0
	- d_ff: feedforward dimension
	- dropout_rate

	- batch_size: micro-batch size per step
	- accumulate_grad_batches: gradient accumulation steps (effective batch = batch_size * accumulate_grad_batches)
	- num_workers
	- num_epochs
	- warmup_steps: linear warmup steps for the Noam LR schedule
	- lr_scale: multiplicative factor for the Noam LR schedule
	- gradient_clip_val: max gradient norm for clipping (None to disable)
	- label_smoothing: cross-entropy label smoothing factor

	- tokenizer_file: path template using {src}, {tgt}, and {vocab_size}
	- log_dir
	- experiment_name
	- checkpoint_dir
	"""

	# Full Transformer Base config (~60.6M with shared 32k vocab)
	return {
		"dataset_name": "Helsinki-NLP/opus-100",
		"lang_src": "en",
		"lang_tgt": "it",
		"seq_len": 350,
		"vocab_size": 32000,
		"share_embeddings": True,
		"d_model": 512,
		"num_layers": 6,
		"num_heads": 8,
		"d_ff": 2048,
		"dropout_rate": 0.1,
		"batch_size": 16,
		"accumulate_grad_batches": 4,
		"num_workers": 4,
		"num_epochs": 10,
		"warmup_steps": 4000,
		"lr_scale": 1.0,
		"gradient_clip_val": 1.0,
		"label_smoothing": 0.1,
		"tokenizer_file": "Transformer/tokenizer_{src}_{tgt}_{vocab_size}.json",
		"log_dir": "Transformer/logs",
		"experiment_name": "transformer",
		"checkpoint_dir": "Transformer/checkpoints",
	}

	# Reduced config (~9.4M with shared 8k vocab, suited for smaller datasets like opus_books)
	# return {
	# 	"dataset_name": "Helsinki-NLP/opus_books",
	# 	"lang_src": "en",
	# 	"lang_tgt": "it",
	# 	"seq_len": 350,
	# 	"vocab_size": 8000,
	# 	"share_embeddings": True,
	# 	"d_model": 256,
	# 	"num_layers": 4,
	# 	"num_heads": 8,
	# 	"d_ff": 1024,
	# 	"dropout_rate": 0.2,
	# 	"batch_size": 32,
	# 	"accumulate_grad_batches": 1,
	# 	"num_workers": 4,
	# 	"num_epochs": 20,
	# 	"warmup_steps": 4000,
	# 	"lr_scale": 1.0,
	# 	"gradient_clip_val": 1.0,
	# 	"label_smoothing": 0.1,
	# 	"tokenizer_file": "Transformer/tokenizer_{src}_{tgt}_{vocab_size}.json",
	# 	"log_dir": "Transformer/logs",
	# 	"experiment_name": "transformer",
	# 	"checkpoint_dir": "Transformer/checkpoints",
	# }
