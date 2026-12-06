from pathlib import Path
from typing import Any

import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint, OnExceptionCheckpoint


def build_checkpoint_callbacks(config: dict[str, Any]) -> list[L.Callback]:

	"""
	Build Lightning checkpoint callbacks for training:
	1. Best `val_loss` checkpoint + end-of-epoch `last.ckpt`.
	2. Optional mid-epoch `last.ckpt` every `save_every_n_steps` optimizer steps.
	3. `on_exception.ckpt` saved immediately on KeyboardInterrupt.
	"""

	checkpoint_dir = Path(config["checkpoint_dir"])

	best_checkpoint = ModelCheckpoint(
		dirpath=checkpoint_dir,
		filename="transformer-{epoch:02d}-{val_loss:.2f}",
		monitor="val_loss",
		mode="min",
		save_top_k=1,
		save_last=True,
		enable_version_counter=False,
	)

	callbacks: list[L.Callback] = [best_checkpoint]

	save_every_n_steps = config.get("save_every_n_steps")
	if save_every_n_steps:
		step_checkpoint = ModelCheckpoint(
			dirpath=checkpoint_dir,
			filename="last",
			save_top_k=1,
			every_n_train_steps=int(save_every_n_steps),
			save_on_train_epoch_end=False,
			enable_version_counter=False,
		)
		callbacks.append(step_checkpoint)

	# Save on_exception.ckpt immediately on KeyboardInterrupt so mid-epoch progress isn't lost
	exception_checkpoint = OnExceptionCheckpoint(
		dirpath=checkpoint_dir,
		filename="on_exception",
	)
	callbacks.append(exception_checkpoint)

	return callbacks


def get_resume_checkpoint(config: dict[str, Any]) -> str | None:

	"""
	Return the newest resumable checkpoint (`on_exception.ckpt` or `last.ckpt`)
	when `resume` is enabled in `config`, otherwise None.
	"""

	if not config.get("resume", True):
		return None

	checkpoint_dir = Path(config["checkpoint_dir"])
	candidates = [
		p for p in (checkpoint_dir / "on_exception.ckpt", checkpoint_dir / "last.ckpt")
		if p.exists()
	]
	if not candidates:
		return None

	newest_ckpt = max(candidates, key=lambda p: p.stat().st_mtime)
	return str(newest_ckpt)


def get_best_checkpoint(checkpoint_dir: Path) -> Path:

	"""
	Find the best model checkpoint in `checkpoint_dir` by lowest `val_loss`,
	falling back to `last.ckpt` or `on_exception.ckpt`.
	"""

	candidates = sorted(
		checkpoint_dir.glob("transformer-*.ckpt"),
		key=lambda p: float(p.stem.rsplit("=", 1)[-1]),
	)

	if candidates:
		return candidates[0]

	for fallback_name in ("last.ckpt", "on_exception.ckpt"):
		fallback = checkpoint_dir / fallback_name
		if fallback.exists():
			return fallback

	raise FileNotFoundError(f"No checkpoints found in {checkpoint_dir}")
