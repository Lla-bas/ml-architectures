import sys

from .inference import infer
from .train import train_model

if __name__ == "__main__":
	mode = sys.argv[1] if len(sys.argv) > 1 else ""
	if mode == "train":
		train_model()
	elif mode == "infer":
		infer()
	else:
		print("Usage: python -m Transformer.main [train|infer]")
