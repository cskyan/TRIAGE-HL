# TRIAGE-HL

TRIAGE-HL scores protein pairs and maps binding surfaces on an RNA-binding protein and its partner. The pair classifier combines three readouts: selected residues (L1), cross-chain residue pairs (L2), and pooled sequence context (L3). A separately fitted DualSurface model scores nucleotide-contact residues on the anchor and protein-contact residues on both chains. The classifier and the annotator use different checkpoints.

## Quick start

Use Python 3.10 or later. From the repository root, run:

```bash
python -m pip install -r requirements.txt
python example.py
```

The example uses synthetic inputs and random weights. It prints the pair score averaged over both chain orders, the three fusion weights for the forward order, and the highest-scoring residue in each surface track. Residue positions in the output are one-based. For inference on your own pair, supply two floating-point tensors saved with `torch.save`, each with shape `[residues, 1309]`, and the corresponding trained weights:

```bash
python example.py --anchor ".../anchor.pt" --partner ".../partner.pt" --pair-checkpoint ".../pair/best.pt" --surface-checkpoint ".../surface/triage_dualsurface_pretrain.pt"
```

Throughout the examples, replace `...` with your own directories. Use an empty output directory for each run.

## Code and inputs

| File | Purpose |
| --- | --- |
| `example.py` | Run one pair through the classifier and the surface annotator. |
| `prepare_features.py` | Build ESM-2 features from FASTA and assemble the inputs for each task. |
| `train.py` | Train the Base model, a Bernett or Expanded classifier, or a DualSurface annotator. |
| `evaluate.py` | Score a validation or test split from a trained checkpoint. |
| `triage_hl/` | Model, objectives, data loaders, training routines, and protocol settings. |
| `data/expanded/` | RBP400-Expanded pair identifiers, labels, and fixed train, validation, and test assignments. |

The repository includes code and the Expanded split tables. Supply the external datasets, residue features, and trained weights for runs that use them. The quick-start example needs none of these files.

### Dataset downloads

| Dataset | Use in TRIAGE-HL | Data access |
| --- | --- | --- |
| RBP400 (author-curated) | Single-protein RNA-site evaluation on the gold and temporal subsets | [Download RBP400](https://zenodo.org/records/21320101/files/RBP400.rar?download=1) from the [authors' Zenodo archive](https://doi.org/10.5281/zenodo.21320101). |
| RBP400-Expanded (author-curated) | Protein-pair classification with human IntAct positives and curated Negatome negatives | [Download RBP400-Expanded](https://zenodo.org/records/21320101/files/RBP400_Expanded.rar?download=1). The exact TRIAGE-HL splits are [training](data/expanded/train.tsv), [validation](data/expanded/val.tsv), and [test](data/expanded/test.tsv). |
| DualSurface-RNA (author-curated) | Nucleotide-contact and protein-interface labels for paired protein chains | [Download source structures from RCSB PDB](https://www.rcsb.org/downloads). The processed residue labels and five-fold assignments are study-specific and are not included in this repository. |
| Bernett gold standard | Independent protein-pair benchmark | [Figshare files, version 3](https://figshare.com/articles/dataset/PPI_prediction_from_sequence_gold_standard_dataset/21591618/3). Use Intra1 for training, Intra0 for validation, and Intra2 for testing. |
| Docking Benchmark 5.5 (DB5.5) | Structural interfaces for Base pretraining | [Download the DB5.5 structures](https://zenodo.org/records/8318002/files/benchmark5.5.tgz?download=1). |
| TUnA pair data | Interaction labels for Base training | [Original pair tables and protein sequences](https://github.com/Wang-lab-UCSD/TUnA/tree/main/data/raw/bernett). The Base pipeline uses the Intra0 pairs. |

**Case-study data.** HepG2 knockdown expression counts are available under [GSE157622](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE157622), and the lung cell-line expression datasets under [GSE164813](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE164813) and [GSE262212](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE262212). The HepG2 eCLIP experiments cover [SFPQ](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE92193), [HNRNPK](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE92089), [QKI](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE91883), [SRSF7](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE91829), and [TIAL1](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE177133). The lung regulons come from the `LC_cancer` example in [RBPreg](https://github.com/ComputationalEpigeneticsLab/RBPreg).

### Prepare residue features

For feature extraction, install `fair-esm` and use the official ESM-2 650M checkpoint (`esm2_t33_650M_UR50D.pt`). The sequence directory holds one FASTA record per file, named for its protein identifier. Training and evaluation can also read existing feature caches directly.

```bash
python -m pip install fair-esm
python prepare_features.py expanded --sequences ".../seq" --esm ".../esm2_t33_650M_UR50D.pt" --output ".../expanded-features" --device cuda
```

| Task | Feature format |
| --- | --- |
| Expanded | One `<protein_id>.npz` containing the canonical sequence prefix (`sequence`) and its layer-33 ESM matrix (`embedding`, up to 512 × 1280). The loader checks the prefix against `<protein_id>.fa` and pads 29 auxiliary channels with zeros. |
| Bernett | One `<protein_id>.npy` with 1309 columns: 1280 ESM values, 20 PSSM values in `ARNDCQEGHILKMFPSTWYV` order, eight one-hot DSSP states in `HGIEBTSC` order, and one zero channel. ESM sees up to 1022 residues and the classifier uses the first 512. For `prepare_features.py bernett`, add `--pssm ".../pssm" --dssp ".../dssp"` for the per-protein annotation arrays. |
| DualSurface | The prepared dataset supplies the anchor and partner manifests, per-residue labels, masks, native coordinates, sequence map, and five fold assignments. `prepare_features.py surface` writes the `by_sha256` cache expected by the dataset loader. Training and scoring use up to 1024 residues per chain. |

## Pair classification

**RBP400-Expanded.** The supplied split has 562 training, 113 validation, and 121 test pairs. The original classifier starts from the fold-0 DualSurface Full-J weights. It trains on both chain orders, centers the active branch logits using the training set, and selects the epoch by validation MCC at a threshold of 0.5. Evaluation averages the two predicted probabilities for each pair.

```bash
python train.py expanded --features ".../expanded-features" --sequences ".../seq" --init ".../fold-0/triage_dualsurface_pretrain.pt" --mode full --seed 7 --output ".../expanded/full/seed-7"
python evaluate.py expanded --features ".../expanded-features" --sequences ".../seq" --checkpoint ".../expanded/full/seed-7/best.pt" --split test --output ".../expanded-test"
```

The seven branch configurations are `full`, `l1_l2`, `l1_l3`, `l2_l3`, `l1_only`, `l2_only`, and `l3_only`. The training seeds were 7, 19, 23, 37, 42, 66, and 78. For the full comparison, train every configuration and seed before scoring the fixed test set.

**Bernett.** Supply tab-separated `train.tsv`, `val.tsv`, and `test.tsv` with columns `protein_A`, `protein_B`, and `label` (0 or 1). Use Intra1 for training, Intra0 for validation, and Intra2 for testing. The classifier starts from random weights. The default run uses AdamW, batch size 16, and a maximum of 12 epochs. Validation MCC selects the checkpoint. Test AP averages precision at positive ranks.

```bash
python train.py bernett --splits ".../bernett-splits" --features ".../bernett-features" --seed 7 --output ".../bernett/seed-7"
python evaluate.py bernett --splits ".../bernett-splits" --features ".../bernett-features" --checkpoint ".../bernett/seed-7/best.pt" --split test --output ".../bernett-test"
```

Both pair evaluators write `predictions.tsv` and `metrics.json`.

## Surface annotation

Start each fold from the shared Base checkpoint. Full-J and Union select checkpoints using the original native-coordinate validation criteria. Full-R and RNA-only select by coordinate-free anchor-level nucleotide-contact AP. For this matched comparison, keep the initial weights, fold, and seed identical between the two runs.

| Mode | Supervision | Validation criterion |
| --- | --- | --- |
| `full-j` | Anchor nucleotide contacts and protein contacts on both chains | Pooled nucleotide AP + pooled interface AP − 0.05 × validation loss |
| `union` | Union of anchor nucleotide and protein-interface labels | Pooled union AP − 0.05 × validation loss |
| `full-r` | Same three targets as Full-J | Mean anchor nucleotide AP |
| `rna-only` | Anchor nucleotide contacts | Mean anchor nucleotide AP |

```bash
python train.py surface --mode full-j --dataset ".../DualSurface-RNA" --features ".../surface-features" --init ".../base/triage_topk_final.pt" --fold 0 --output ".../full-j/fold-0"
python train.py surface --mode full-r --dataset ".../DualSurface-RNA" --features ".../surface-features" --init ".../base/triage_topk_final.pt" --fold 0 --seed 7 --output ".../full-r/fold-0"
python evaluate.py surface --dataset ".../DualSurface-RNA" --features ".../surface-features" --checkpoint ".../full-r/fold-0/best.pt" --fold 0 --split test --output ".../surface-test/fold-0"
```

Use folds 0 through 4. For Full-J and Union, the selected file is `triage_dualsurface_pretrain.pt`. Full-R and RNA-only write `best.pt`. At evaluation, scores for a repeated anchor are averaged across partners before its nucleotide-contact AP is computed. Protein-interface AP combines valid positions from both chains within each event. The output directory contains the per-fold metrics, anchor and event results, and nucleotide-label predictions.

### Train the shared Base

The three Base stages use prepared DB5.5 structural examples and TUnA pair examples. Under the data directory, the loaders expect `site_data/site_global` (contact and residue annotation tables), `pair_data/TUnA_Intra0/fourpack` (pair tables, FASTA and residue annotations), and the corresponding `esm_embeddings/site` and `esm_embeddings/pair` caches. Use the original prepared input layout and seed for a comparison with an archived run.

```bash
python train.py base --stage struct_pretrain --data ".../base-data" --output ".../base-struct"
python train.py base --stage pair_fusion --data ".../base-data" --init ".../base-struct/triage_topk_stage1_struct.pt" --output ".../base-pair"
python train.py base --stage joint_finetune --data ".../base-data" --init ".../base-pair/triage_topk_stage2_pair.pt" --output ".../base"
```

