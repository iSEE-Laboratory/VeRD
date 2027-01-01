"""CUDA training entry for the paper VeRD configuration."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "external/GSDM"), str(ROOT)]

if __name__ == "__main__":
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        # The actual trainer imports PyTorch before parsing CLI arguments.
        # Show the true entrypoint's options without constructing a network.
        import importlib.util
        if importlib.util.find_spec("torch") is None:
            print("Install the dependencies first: python -m pip install -r requirements.txt")
            print("Then rerun python scripts/train.py --help.")
            raise SystemExit(1)
    from train_rm_phase0b import main
    main()
