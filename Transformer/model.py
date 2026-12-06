import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

class InputEmbeddings(nn.Module):

	""" 
	Converts token IDs into dense vectors of size d_model
	and scales the resulting embeddings so they are not
	too small when added to the positional encodings.
	"""

	def __init__(self, d_model: int, vocab_size: int) -> None:
		super().__init__()
		self.d_model = d_model
		self.vocab_size = vocab_size
		self.embedding = nn.Embedding(vocab_size, d_model)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		return self.embedding(x) * math.sqrt(self.d_model)



class PositionalEncoding(nn.Module):

	""" 
	1. Computes a unlearned positional encoding matrix using sine and cosine functions.
	2. Adds the positional encodings to the input embeddings.
	3. Applies dropout to the sum.
	"""

	pe: torch.Tensor

	def __init__(self, d_model: int, seq_len: int, dropout: float) -> None:
		super().__init__()
		self.d_model = d_model
		self.seq_len = seq_len
		self.dropout = nn.Dropout(dropout)

		# Create a matrix of shape (seq_len, d_model)
		pe = torch.zeros(seq_len, d_model)

		# Create a vector of shape (seq_len, 1)
		position = torch.arange(0, seq_len, dtype=torch.float).unsqueeze(
			1
		)  # (seq_len, 1)
		div_term = torch.exp(
			torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
		)

		# Apply the sin to even positions
		pe[:, 0::2] = torch.sin(position * div_term)

		# Apply the cos to odd positions
		pe[:, 1::2] = torch.cos(position * div_term)

		pe = pe.unsqueeze(0)  # (i, Seq_len, d_model)

		# Save the tensor as an unlearned parameter
		self.register_buffer("pe", pe)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		x = x + (self.pe[:, : x.shape[1], :]).requires_grad_(False)
		x = self.dropout(x)
		return x



class MultiHeadAttentionBlock(nn.Module):

	""" 
	1. Projects inputs into Q, K, V vectors.
	2. Splits them among h heads.
	3. Computes scaled dot-product attention in parallel.
	4. Concatenates the heads and projects the result.

	Used in both encoder and decoder.
	Decoder has additional cross attention block that takes encoder output as K and V.
	Decoder uses a causal mask to prevent attending to future tokens.
	"""

	def __init__(self, d_model: int, h: int) -> None:
		super().__init__()
		self.d_model = d_model
		self.h = h

		assert d_model % h == 0, "d_model is not divisible by h"

		self.d_k = d_model // h  # Dimension per head (d_k == d_v)

		# Learned projections. Computing one (d_model, d_model) matmul is
		# mathematically identical to h separate (d_model, d_k) matmuls, just faster on GPU.
		self.w_q = nn.Linear(d_model, d_model)
		self.w_k = nn.Linear(d_model, d_model)
		self.w_v = nn.Linear(d_model, d_model)

		# Output projection: mixes information across the concatenated heads
		self.w_o = nn.Linear(d_model, d_model)

	@staticmethod
	def attention(
		query: torch.Tensor,
		key: torch.Tensor,
		value: torch.Tensor,
		mask: torch.Tensor | None,
	) -> torch.Tensor:

		"""
		Computes scaled dot-product attention.
		"""
		attn_mask = mask.bool() if mask is not None else None
		return F.scaled_dot_product_attention(query, key, value, attn_mask=attn_mask)

		# --- Manual reference implementation ---
		# d_k = query.shape[-1]
		#
		# # key.transpose(-2, -1): (B, h, S, d_k) -> (B, h, d_k, S)
		# # query @ key.T:         (B, h, S, d_k) @ (B, h, d_k, S) -> (B, h, S, S)
		# # Scale by sqrt(d_k) to prevent large dot products from pushing softmax into flat regions.
		# attention_scores = (query @ key.transpose(-2, -1)) / math.sqrt(d_k)
		#
		# # Apply mask before softmax so masked positions become ~0 after exponentiation
		# if mask is not None:
		# 	attention_scores = attention_scores.masked_fill(mask == 0, -1e9)
		#
		# # Normalize along the last dim (keys) so each query token's weights sum to 1
		# attention_scores = attention_scores.softmax(dim=-1)
		#
		# # (B, h, S, S) @ (B, h, S, d_k) -> (B, h, S, d_k)
		# return attention_scores @ value

	def forward(
		self,
		q: torch.Tensor,
		k: torch.Tensor,
		v: torch.Tensor,
		mask: torch.Tensor | None,
	) -> torch.Tensor:

		# Project inputs into Q, K, V spaces: (B, S, d_model) -> (B, S, d_model)
		query: torch.Tensor = self.w_q(q)
		key: torch.Tensor = self.w_k(k)
		value: torch.Tensor = self.w_v(v)

		# Split into h heads:
		# 1. view:      (B, S, d_model) -> (B, S, h, d_k)  (slice each token into h vectors)
		# 2. transpose: (B, S, h, d_k)  -> (B, h, S, d_k)  (treat h as a batch dim so '@' runs all heads in parallel)
		query = query.view(query.shape[0], query.shape[1], self.h, self.d_k).transpose(1, 2)
		key = key.view(key.shape[0], key.shape[1], self.h, self.d_k).transpose(1, 2)
		value = value.view(value.shape[0], value.shape[1], self.h, self.d_k).transpose(1, 2)

		# Run scaled dot-product attention in parallel across all heads: (B, h, S, d_k)
		x = MultiHeadAttentionBlock.attention(query, key, value, mask)

		# Recombine heads:
		# 1. transpose(1, 2): (B, h, S, d_k) -> (B, S, h, d_k)  (group all head outputs per token)
		# 2. contiguous():    fix memory layout after transpose so view() can operate on it
		# 3. view():          (B, S, h, d_k) -> (B, S, d_model) (concatenate heads back into one vector)
		x = x.transpose(1, 2).contiguous().view(x.shape[0], -1, self.h * self.d_k)

		# Final linear projection to blend features across the previously isolated heads: (B, S, d_model)
		return self.w_o(x)

class FeedForwardBlock(nn.Module):

	"""
	1. Applies a linear transformation to increase the embedding dimension from d_model to d_ff.
	2. Applies a ReLU for non-linearity.
	3. Applies a second linear transformation to reduce the embedding dimension back to d_model.

	Essentially a two-layer MLP applied to each token independently after attention.
	It contains the majority of the model's parameters, scaling with d_ff.
	"""

	def __init__(self, d_model: int, d_ff: int) -> None:
		super().__init__()
		self.linear_1 = nn.Linear(d_model, d_ff)  # W1 + B1
		self.linear_2 = nn.Linear(d_ff, d_model)  # W2 + B2

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		# (Batch, Seq_len, d_model) --> (Batch, Seq_len, d_ff) --> (Batch, Seq_len, d_model)
		return self.linear_2(torch.relu(self.linear_1(x)))



class EncoderBlock(nn.Module):

	"""
	1. Applies multi-head self-attention to the input.
	2. Applies a feed-forward network to the output of attention.
	3. Each sub-layer has a residual connection with dropout.
	"""

	def __init__(
		self,
		d_model: int,
		self_attention_block: MultiHeadAttentionBlock,
		feed_forward_block: FeedForwardBlock,
		dropout: float,
	) -> None:
		super().__init__()
		self.self_attention_block = self_attention_block
		self.feed_forward_block = feed_forward_block

		# Pre-LN residual sublayers
		self.norm1 = nn.LayerNorm(d_model, eps=1e-6)
		self.norm2 = nn.LayerNorm(d_model, eps=1e-6)
		self.dropout = nn.Dropout(dropout)

	def forward(self, x: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:

		# Pre-LN Self-Attention + Residual
		norm_x = self.norm1(x)
		x = x + self.dropout(self.self_attention_block(norm_x, norm_x, norm_x, src_mask))

		# Pre-LN Feed-Forward + Residual
		x = x + self.dropout(self.feed_forward_block(self.norm2(x)))
		return x



class DecoderBlock(nn.Module):

	"""
	1. Applies MASKED multi-head self-attention to the input.
	2. Applies multi-head cross-attention using Q and taking K and V from the encoder output.
	3. Applies a feed-forward network to the output of cross-attention.
	*. Each sub-layer has a residual connection with dropout.
	"""

	def __init__(
		self,
		d_model: int,
		self_attention_block: MultiHeadAttentionBlock,
		cross_attention_block: MultiHeadAttentionBlock,
		feed_forward_block: FeedForwardBlock,
		dropout: float,
	) -> None:
		super().__init__()
		self.self_attention_block = self_attention_block
		self.cross_attention_block = cross_attention_block
		self.feed_forward_block = feed_forward_block

		# Pre-LN residual sublayers
		self.norm1 = nn.LayerNorm(d_model, eps=1e-6)
		self.norm2 = nn.LayerNorm(d_model, eps=1e-6)
		self.norm3 = nn.LayerNorm(d_model, eps=1e-6)
		self.dropout = nn.Dropout(dropout)

	def forward(
		self,
		x: torch.Tensor,
		encoder_output: torch.Tensor,
		src_mask: torch.Tensor,
		tgt_mask: torch.Tensor,
	) -> torch.Tensor:

		# Pre-LN Self-Attention + Residual
		norm_x = self.norm1(x)
		x = x + self.dropout(self.self_attention_block(norm_x, norm_x, norm_x, tgt_mask))

		# Pre-LN Cross-Attention + Residual
		x = x + self.dropout(
			self.cross_attention_block(self.norm2(x), encoder_output, encoder_output, src_mask)
		)

		# Pre-LN Feed-Forward + Residual
		x = x + self.dropout(self.feed_forward_block(self.norm3(x)))
		return x



class Transformer(nn.Module):

	"""
		1. Applies a stack of N encoder blocks + final LayerNorm to the source input.
		2. Applies a stack of N decoder blocks + final LayerNorm to the target input, using the encoder output for cross-attention.
		3. Projects the decoder output to the target vocabulary size for token prediction.

		Within each layer, all tokens in the sequence are processed in parallel.
		However, the sequence representation still passes sequentially through the
		N + N layers.

		During inference, the target sequence is generated sequentially, one token at a time.
	"""

	def __init__(
		self,
		encoder_layers: nn.ModuleList,
		decoder_layers: nn.ModuleList,
		encoder_norm: nn.LayerNorm,
		decoder_norm: nn.LayerNorm,
		src_embed: InputEmbeddings,
		tgt_embed: InputEmbeddings,
		pos_encoding: PositionalEncoding,
		proj: nn.Linear,
	) -> None:
		super().__init__()
		self.encoder_layers = encoder_layers
		self.decoder_layers = decoder_layers
		self.encoder_norm = encoder_norm
		self.decoder_norm = decoder_norm
		self.src_embed = src_embed
		self.tgt_embed = tgt_embed
		self.pos_encoding = pos_encoding
		self.proj = proj

	def encode(self, src: torch.Tensor, src_mask: torch.Tensor) -> torch.Tensor:
		src = self.pos_encoding(self.src_embed(src))
		for layer in self.encoder_layers:
			src = layer(src, src_mask)
		return self.encoder_norm(src)

	def decode(
		self,
		encoder_output: torch.Tensor,
		src_mask: torch.Tensor,
		tgt: torch.Tensor,
		tgt_mask: torch.Tensor,
	) -> torch.Tensor:
		tgt = self.pos_encoding(self.tgt_embed(tgt))
		for layer in self.decoder_layers:
			tgt = layer(tgt, encoder_output, src_mask, tgt_mask)
		return self.decoder_norm(tgt)

	def project(self, x: torch.Tensor) -> torch.Tensor:
		return self.proj(x)


def build_transformer(
	src_vocab_size: int,
	tgt_vocab_size: int,
	src_seq_len: int,
	tgt_seq_len: int,
	d_model: int = 512,
	N: int = 6,
	h: int = 8,
	dropout: float = 0.1,
	d_ff: int = 2048,
	share_embeddings: bool = True,
) -> Transformer:

	"""
	Builds a Transformer model with the specified hyperparameters.
	Expects `d_model` to be divisible by `h`.

	Ties target embeddings with the output projection (and source embeddings
	when `share_embeddings=True`). Initializes linear weights with Xavier
	uniform and embeddings with Normal(0, d_model ** -0.5).
	"""

	src_embed = InputEmbeddings(d_model, src_vocab_size)
	if share_embeddings:
		assert src_vocab_size == tgt_vocab_size, (
			"Shared embeddings require src_vocab_size == tgt_vocab_size"
		)
		tgt_embed = src_embed
	else:
		tgt_embed = InputEmbeddings(d_model, tgt_vocab_size)

	pos_encoding = PositionalEncoding(d_model, max(src_seq_len, tgt_seq_len), dropout)

	encoder_blocks: list[EncoderBlock] = []
	for _ in range(N):
		encoder_self_attention_block = MultiHeadAttentionBlock(d_model, h)
		feed_forward_block = FeedForwardBlock(d_model, d_ff)
		encoder_block = EncoderBlock(
			d_model, encoder_self_attention_block, feed_forward_block, dropout
		)
		encoder_blocks.append(encoder_block)

	decoder_blocks: list[DecoderBlock] = []
	for _ in range(N):
		decoder_self_attention_block = MultiHeadAttentionBlock(d_model, h)
		decoder_cross_attention_block = MultiHeadAttentionBlock(d_model, h)
		feed_forward_block = FeedForwardBlock(d_model, d_ff)
		decoder_block = DecoderBlock(
			d_model,
			decoder_self_attention_block,
			decoder_cross_attention_block,
			feed_forward_block,
			dropout,
		)
		decoder_blocks.append(decoder_block)

	proj = nn.Linear(d_model, tgt_vocab_size)
	proj.weight = tgt_embed.embedding.weight

	encoder_norm = nn.LayerNorm(d_model, eps=1e-6)
	decoder_norm = nn.LayerNorm(d_model, eps=1e-6)

	transformer = Transformer(
		nn.ModuleList(encoder_blocks),
		nn.ModuleList(decoder_blocks),
		encoder_norm,
		decoder_norm,
		src_embed,
		tgt_embed,
		pos_encoding,
		proj,
	)

	# Weight initialization:
	# - Xavier uniform for linear projection weights (skip `proj` since its weight is tied to embeddings).
	# - Normal(0, d_model ** -0.5) for embeddings so scaling by sqrt(d_model) yields unit variance
	#   at initialization, matching the scale of the sinusoidal positional encodings.
	for module in transformer.modules():
		if isinstance(module, nn.Linear):
			if module is not proj:
				nn.init.xavier_uniform_(module.weight)
			if module.bias is not None:
				nn.init.zeros_(module.bias)
		elif isinstance(module, nn.Embedding):
			nn.init.normal_(module.weight, mean=0.0, std=d_model**-0.5)

	return transformer


def get_model(
	config: dict[str, Any],
	vocab_size_src: int,
	vocab_size_tgt: int | None = None,
) -> Transformer:

	"""
	Instantiate a Transformer model using hyperparameters from `config`.

	Expects `config` to contain `seq_len` and `d_model`, with optional overrides
	for `num_layers` (default 6), `num_heads` (default 8), `dropout_rate`
	(default 0.1), `d_ff` (default 2048), and `share_embeddings` (default True
	when source and target vocab sizes match).
	"""

	if vocab_size_tgt is None:
		vocab_size_tgt = vocab_size_src

	share_embeddings = config.get("share_embeddings", vocab_size_src == vocab_size_tgt)

	return build_transformer(
		src_vocab_size=vocab_size_src,
		tgt_vocab_size=vocab_size_tgt,
		src_seq_len=config["seq_len"],
		tgt_seq_len=config["seq_len"],
		d_model=config["d_model"],
		N=config.get("num_layers", 6),
		h=config.get("num_heads", 8),
		dropout=config.get("dropout_rate", 0.1),
		d_ff=config.get("d_ff", 2048),
		share_embeddings=share_embeddings,
	)
