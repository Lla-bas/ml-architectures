from typing import Any

import lightning as L
import torch
import torch.nn as nn
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger
from tokenizers import Tokenizer

from .config import get_config
from .dataset import causal_mask, get_dataset
from .model import get_model


class LitTransformer(L.LightningModule):

	def __init__(
		self,
		config: dict[str, Any],
		tokenizer: Tokenizer,
	) -> None:
		super().__init__()
		self.config = config
		self.tokenizer = tokenizer
		self.save_hyperparameters(ignore=["tokenizer"])

		# Initialize the Transformer model
		self.model = get_model(
			config,
			vocab_size_src=tokenizer.get_vocab_size(),
		)

		# Get [PAD] token ID
		pad_id = tokenizer.token_to_id("[PAD]")
		if pad_id is None:
			raise ValueError("Tokenizer is missing required [PAD] token")

		# CrossEntropyLoss supports label_smoothing and is mathematically identical on log_softmax outputs
		self.loss_fn = nn.CrossEntropyLoss(
			ignore_index=pad_id,
			label_smoothing=float(config.get("label_smoothing", 0.1)),
		) # Ignores [PAD] tokens


	def forward(
		self,
		encoder_input: torch.Tensor,
		encoder_mask: torch.Tensor,
		decoder_input: torch.Tensor,
		decoder_mask: torch.Tensor,
	) -> torch.Tensor:
		
		# Chain encoder, decoder and projection layers and returns output logits
		encoder_output = self.model.encode(encoder_input, encoder_mask)
		decoder_output = self.model.decode(encoder_output, encoder_mask, decoder_input, decoder_mask)
		return self.model.project(decoder_output)


	def _compute_loss(self, batch: dict[str, Any]) -> torch.Tensor:

		"""
		Compute token-level cross-entropy loss for a batch.

		Flattens the batch and sequence dimensions because CrossEntropyLoss
		requires 2D logits paired with 1D target indices.
		"""

		proj_output = self(
			batch["encoder_input"],
			batch["encoder_mask"],
			batch["decoder_input"],
			batch["decoder_mask"],
		)  # (B, seq_len, tgt_vocab_size)

		label: torch.Tensor = batch["label"]  # (B, seq_len)

		return self.loss_fn(
			proj_output.view(-1, self.tokenizer.get_vocab_size()),
			label.view(-1),
		)


	def training_step(self, batch: dict[str, Any], batch_idx: int) -> torch.Tensor:

		# Compute train loss
		loss = self._compute_loss(batch)

		# Log train loss
		self.log(
			"train_loss",
			loss,
			prog_bar=True,
			on_step=True,
			on_epoch=True,
			batch_size=batch["encoder_input"].size(0),
		)

		# Return loss for backprop
		return loss


	def validation_step(self, batch: dict[str, Any], batch_idx: int) -> torch.Tensor:

		# Compute val loss
		loss = self._compute_loss(batch)

		# Log val loss
		self.log(
			"val_loss",
			loss,
			prog_bar=True,
			on_step=False,
			on_epoch=True,
			batch_size=batch["encoder_input"].size(0),
		)

		# Print sample translation
		"""
		 if batch_idx == 0:
			src = batch["encoder_input"][0:1]
			src_mask = batch["encoder_mask"][0:1]
			pred_ids = self.greedy_decode(src, src_mask, max_len=self.config["seq_len"])
			pred_text = self.tokenizer.decode(pred_ids.detach().cpu().tolist())
			self.print(
				f"\n[Epoch {self.current_epoch}] Sample translation:\n"
				f"  SRC:  {batch['src_text'][0]}\n"
				f"  TGT:  {batch['tgt_text'][0]}\n"
				f"  PRED: {pred_text}\n"
			)
		"""
		return loss

	@torch.no_grad()
	def greedy_decode(
		self, source: torch.Tensor, source_mask: torch.Tensor, max_len: int
	) -> torch.Tensor:

		"""
		Translate a single source sequence one token at a time.
		"""

		# Look up special token IDs for starting and stopping generation
		sos_idx = self.tokenizer.token_to_id("[SOS]")
		eos_idx = self.tokenizer.token_to_id("[EOS]")
		if sos_idx is None or eos_idx is None:
			raise ValueError("Tokenizer is missing [SOS] or [EOS] token")

		# Encode the source sequence once
		encoder_output = self.model.encode(source, source_mask)

		# Start the target sequence with a single [SOS] token
		decoder_input = torch.full((1, 1), sos_idx, dtype=source.dtype, device=self.device)

		# Generate one token per step until [EOS] or max_len
		while decoder_input.size(1) < max_len:
		
			# Causal mask for the current generated prefix length
			decoder_mask = causal_mask(decoder_input.size(1)).to(self.device)

			# Decode current target prefix attending to encoder output
			out = self.model.decode(encoder_output, source_mask, decoder_input, decoder_mask)

			# Project only the newest position to target vocab logits
			prob = self.model.project(out[:, -1])

			# Greedy selection
			next_word = int(torch.argmax(prob, dim=1).item())

			# Append the predicted token
			decoder_input = torch.cat(
				[
					decoder_input,
					torch.tensor([[next_word]], dtype=source.dtype, device=self.device),
				],
				dim=1,
			)

			# Stop early 
			if next_word == eos_idx:
				break

		return decoder_input.squeeze(0)


	def configure_optimizers(self) -> dict[str, Any]:

		"""
		Configure Adam and the paper's Noam learning rate schedule.

		LR warms up linearly for warmup_steps, then decays proportionally to
		step ** -0.5, scaled by lr_scale * d_model ** -0.5.
		"""

		lr_scale = float(self.config.get("lr_scale", 1.0))
		optimizer = torch.optim.Adam(
			self.parameters(), lr=lr_scale, betas=(0.9, 0.98), eps=1e-9
		)

		d_model = self.config["d_model"]
		warmup_steps = int(self.config.get("warmup_steps", 4000))

		def lr_lambda(step: int) -> float:
			step_num = step + 1
			return (d_model**-0.5) * min(
				step_num**-0.5, step_num * (warmup_steps**-1.5)
			)

		# Step the LR scheduler after every optimizer step
		scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
		return {
			"optimizer": optimizer,
			"lr_scheduler": {"scheduler": scheduler, "interval": "step"},
		}


def train_model() -> None:

	"""
	1. Load config, datasets, shared tokenizer, and Lightning module.
	2. Set up TensorBoard logging and best/last checkpoint saving on `val_loss`.
	3. Run mixed-precision (bf16) training via PyTorch Lightning Trainer.
	"""

	torch.set_float32_matmul_precision("high")
	cfg = get_config()

	# Build dataloaders with dynamic padding and shared bilingual tokenizer
	train_dataloader, val_dataloader, tokenizer = get_dataset(cfg)
	lit_model = LitTransformer(cfg, tokenizer)

	# logger + checkpointing
	logger = TensorBoardLogger(save_dir=cfg["log_dir"], name=cfg["experiment_name"])
	checkpoint_callback = ModelCheckpoint(
		dirpath=cfg["checkpoint_dir"],
		filename="transformer-{epoch:02d}-{val_loss:.2f}",
		monitor="val_loss",
		mode="min",
		save_top_k=1,
		save_last=True,
	)

	trainer = L.Trainer(
		max_epochs=cfg["num_epochs"],
		accelerator="auto",
		devices=1,
		precision="bf16-mixed",
		accumulate_grad_batches=int(cfg.get("accumulate_grad_batches", 1)),
		gradient_clip_val=cfg.get("gradient_clip_val", 1.0),
		logger=logger,
		callbacks=[checkpoint_callback],
	)
	
	trainer.fit(
		lit_model,
		train_dataloaders=train_dataloader,
		val_dataloaders=val_dataloader,
	)


if __name__ == "__main__":
	train_model()
