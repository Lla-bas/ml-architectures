import lightning as L
import torch
from lightning.pytorch.loggers import TensorBoardLogger

from .checkpoint import build_checkpoint_callbacks, get_resume_checkpoint
from .config import get_config
from .dataset import get_dataset
from .lightning_module import LitTransformer


def train_model() -> None:

	"""
	1. Load config, datasets, shared tokenizer, and Lightning module.
	2. Set up TensorBoard logging and checkpoint callbacks.
	3. Resume from the newest saved checkpoint when enabled, running bf16 mixed-precision training.
	"""

	torch.set_float32_matmul_precision("high")
	cfg = get_config()

	# Build dataloaders with dynamic padding and shared bilingual tokenizer
	train_dataloader, val_dataloader, tokenizer = get_dataset(cfg)
	lit_model = LitTransformer(cfg, tokenizer)

	# Logger + checkpointing
	logger = TensorBoardLogger(save_dir=cfg["log_dir"], name=cfg["experiment_name"])
	callbacks = build_checkpoint_callbacks(cfg)

	trainer = L.Trainer(
		max_epochs=cfg["num_epochs"],
		accelerator="auto",
		devices=1,
		precision="bf16-mixed",
		accumulate_grad_batches=int(cfg.get("accumulate_grad_batches", 1)),
		gradient_clip_val=cfg.get("gradient_clip_val", 1.0),
		logger=logger,
		callbacks=callbacks,
	)

	ckpt_path = get_resume_checkpoint(cfg)
	if ckpt_path is not None:
		print(f"Resuming training from checkpoint: {ckpt_path}")

	trainer.fit(
		lit_model,
		train_dataloaders=train_dataloader,
		val_dataloaders=val_dataloader,
		ckpt_path=ckpt_path,
	)


if __name__ == "__main__":
	train_model()
