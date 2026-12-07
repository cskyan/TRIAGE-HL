"""Run one protein pair through the classifier and surface annotation model."""
import argparse
from dataclasses import fields
from pathlib import Path

import torch

from triage_hl import TriageHL, TRIAGEConfig, project_interface_to_residue


def load_model(path, *, surface=False):
    if path is None:
        return TriageHL(TRIAGEConfig(d_model=128, topk=16, topm=64,
                                    l1_single_chain_mode=surface, use_l1_raw_skip=True,
                                    use_l1_multiscale_head=True, use_l1_geom_adapter=True)).eval()
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("mode", "full") != "full":
        raise ValueError("Use a full three-branch checkpoint.")
    config = checkpoint.get("config", {})
    model = TriageHL(TRIAGEConfig(**{
        field.name: config[field.name]
        for field in fields(TRIAGEConfig) if field.name in config
    }))
    model.load_state_dict(checkpoint.get("model_state_dict", checkpoint), strict=True)
    return model.eval()


def load_features(path, width):
    values = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(values, torch.Tensor) or values.ndim != 2 or values.size(1) != width:
        raise ValueError(f"Expected a residue feature tensor with shape [length, {width}].")
    if not values.is_floating_point():
        raise ValueError("Residue features must be floating-point values.")
    if len(values) < 2 or not torch.isfinite(values).all():
        raise ValueError("Use at least two finite residue feature rows per chain.")
    return values.float().unsqueeze(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor", type=Path, metavar="...", help="Anchor residue feature tensor (.pt)")
    parser.add_argument("--partner", type=Path, metavar="...", help="Partner residue feature tensor (.pt)")
    parser.add_argument("--pair-checkpoint", type=Path, metavar="...", help="Full PPI classifier checkpoint")
    parser.add_argument("--surface-checkpoint", type=Path, metavar="...", help="DualSurface annotation checkpoint")
    args = parser.parse_args()
    if (args.anchor is None) != (args.partner is None):
        parser.error("Supply both --anchor and --partner, or omit both.")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.manual_seed(7)
    classifier = load_model(args.pair_checkpoint)
    annotator = load_model(args.surface_checkpoint, surface=True)
    width = classifier.cfg.d_res_in
    if annotator.cfg.d_res_in != width:
        parser.error("The two models require different input feature widths.")
    if args.anchor is None:
        anchor = torch.randn(1, 32, width)
        partner = torch.randn(1, 24, width)
        if width == 1309:
            anchor[..., 1280:] = 0
            partner[..., 1280:] = 0
        print("Inputs: synthetic residue features")
    else:
        anchor = load_features(args.anchor, width)
        partner = load_features(args.partner, width)
        print("Inputs: supplied residue features")
    print("Classifier:", "checkpoint" if args.pair_checkpoint else "random initialization")
    print("Annotator:", "checkpoint" if args.surface_checkpoint else "random initialization")

    with torch.inference_mode():
        pair_a, pair_b = anchor[:, :512], partner[:, :512]
        pair = classifier(resA=pair_a, resB=pair_b)
        reverse = classifier(resA=pair_b, resB=pair_a)
        pair_score = (pair["p_triage"] + reverse["p_triage"]) / 2
        anchor, partner = anchor[:, :1024].clone(), partner[:, :1024].clone()
        anchor[..., 1280:] = 0
        partner[..., 1280:] = 0
        surface = annotator(resA=anchor, resB=partner)
        mask_a = torch.ones(anchor.shape[:2], dtype=torch.bool)
        mask_b = torch.ones(partner.shape[:2], dtype=torch.bool)
        iface_a, iface_b = project_interface_to_residue(surface["S_interface"], mask_a, mask_b)
    print(f"Pair score (mean of both orders): {pair_score.item():.4f}")
    gates = pair["fusion_weights"]
    print("A-B gate weights (L1/L2/L3):", " / ".join(
        f"{gates[key].item():.4f}" for key in ("g_res", "g_interface", "g_pair")
    ))
    for name, scores in (("Anchor RNA", surface["p_res_A"]),
                         ("Anchor interface", iface_a), ("Partner interface", iface_b)):
        position = scores[0].argmax().item()
        print(f"{name}: {scores.size(1)} residues; top position {position + 1}, score {scores[0, position]:.4f}")


if __name__ == "__main__":
    main()
