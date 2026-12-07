"""Score a held-out split using a trained TRIAGE-HL model."""
from triage_hl.cli import main


if __name__ == "__main__":
    main(training=False)
