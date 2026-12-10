# Computational siRNA Design for Influenza A (H1N1) Hemagglutinin

> Built during the five-day workshop *AI-Driven RNA Therapeutics: From Data to Drug Design* (in person, 23-27 March 2026). Workshop instructors and advisors: Dr. Adi Idris (Queensland University of Technology) and Dr. Kamanasish Bhattacharjee.

An siRNA is a 21-nucleotide RNA that can switch off one chosen gene, which makes it an attractive antiviral: the drug is programmed purely by sequence. The hard part is picking which 21 nucleotides. A 1.75 kb viral gene offers 1,732 overlapping candidates, and most of them fail for reasons that have nothing to do with the target: they fold on themselves, bind too tightly or too weakly, load the wrong strand into the silencing complex, or sit in a part of the mRNA that is paired up and inaccessible.

This repository takes the influenza A (H1N1) hemagglutinin gene from GenBank, enumerates all **1,732 candidate 21-mers**, computes about **150 sequence, thermodynamic and RNA-structure features** for each, and narrows them to **389 candidates (22.5%)** with a six-step filter in which every rule has a stated biological reason. The survivors are ranked by target accessibility, GC balance and duplex stability. A small Transformer scorer, inspired by OligoFormer, is then trained on the same candidates and set against the rule filter. That comparison is the most instructive part of the project: the two disagree on most of the model's top picks, and the reason is a lesson about what a model learns when it has no real labels to learn from.

<p align="center">
  <img src="assets/pipeline_overview.png" width="900" alt="Pipeline: GenBank sequence, sliding window, feature engineering, rule filter, ranking, Transformer scoring">
</p>

**Target:** influenza A virus A/California/07/2009 (H1N1) hemagglutinin (HA) gene, GenBank [CY121680.1](https://www.ncbi.nlm.nih.gov/nuccore/CY121680.1), 1,752 nt

**Stack:** Python, Biopython, ViennaRNA, pandas, NumPy, scikit-learn, XGBoost, PyTorch, SHAP, Matplotlib, Jupyter

## Contents

1. [Problem statement](#problem-statement)
2. [Motivation and background](#motivation-and-background)
3. [Repository layout](#repository-layout)
4. [Data](#data)
5. [Methodology](#methodology)
6. [Model architecture](#model-architecture)
7. [Results](#results)
8. [Discussion](#discussion)
9. [Limitations](#limitations)
10. [Conclusion](#conclusion)
11. [Future work](#future-work)
12. [Quickstart](#quickstart)
13. [Citation](#citation)
14. [References](#references)
15. [License](#license)

## Problem statement

### The task

Design an end-to-end pipeline that retrieves a viral mRNA from NCBI GenBank, generates every 21-nt siRNA candidate with a one-nucleotide sliding window, computes sequence-based, thermodynamic and structural features, filters the candidates through an ordered and justified rule set, and produces a final ranked list. A second part asks for an AI model to score the same candidates, rank them, interpret the ranking against the rule-based filter, and explain the model with SHAP. The full brief is in [`docs/problem_statement`](docs/problem_statement/GROUP_ACTIVITY_siRNA_design.pdf).

### Why the filter is not just a set of thresholds

Each rule encodes a mechanism. GC content between 30% and 60% keeps the duplex from being too weak or too stable to unwind. An A or U at the 5′ end of the antisense strand biases the silencing complex towards keeping the correct strand. Poly-nucleotide runs and repetitive motifs produce promiscuous guides. Moderate binding energy avoids both ends of the affinity scale, and the seed region (guide positions 2-8) must not be shared with unintended transcripts. A candidate that passes all of them can still fail if its target site is buried inside the mRNA's secondary structure, so accessibility has to be computed from a fold of the whole 1,752-nt molecule rather than from the 21-mer alone.

### The open question

What happens when a learned scorer and a hand-built rule set are applied to the same 1,732 candidates? Where they agree, the rules gain support. Where they disagree, one of the two is wrong, and working out which is the interesting part.

## Motivation and background

### How an siRNA silences a gene

RNA interference lets a short double-stranded RNA direct a protein complex to one specific transcript and destroy it. The siRNA duplex, 21 nucleotides with two-nucleotide 3′ overhangs, is loaded into the RNA-induced silencing complex (RISC). The Argonaute protein AGO2 unwinds it, keeps the guide (antisense) strand and discards the passenger (sense) strand. The guide then base-pairs with a complementary stretch of the target mRNA, which is cleaved and degraded, so the protein is never translated.

<p align="center">
  <img src="assets/lecture_sirna_structure_and_risc_mechanism.png" width="820" alt="siRNA duplex structure and the RISC silencing mechanism">
</p>
<p align="center"><sub>The siRNA duplex, strand selection by AGO2 and target cleavage inside RISC. Slide from Lecture 1 (A. Idris), workshop materials.</sub></p>

### Why choosing the sequence is the hard part

Strand selection is thermodynamic rather than deliberate, so the ends of the duplex decide which strand becomes the guide: an A/U-rich, weakly paired 5′ end on the antisense strand unwinds first and wins. Off-target silencing is driven by the seed region, so a guide that shares its seed with unrelated transcripts behaves like a microRNA and knocks down genes nobody intended. Secondary structure in the target blocks access to otherwise good sites, and some sequence motifs trigger the innate immune system. The design rules that follow from these mechanisms are summarised below and form the backbone of the filter used here.

<p align="center">
  <img src="assets/lecture_sirna_design_rules_summary.png" width="820" alt="Summary of siRNA sequence design rules">
</p>
<p align="center"><sub>Features an siRNA should have, features to avoid, and where on the target mRNA to aim. Slide from Lecture 2 (A. Idris), which credits <a href="https://doi.org/10.1007/s40259-022-00549-3">doi:10.1007/s40259-022-00549-3</a>.</sub></p>

### Where learned models come in

Rule sets are transparent but coarse: they accept or reject, and within the accepted set they say nothing about which candidate is better. Learned scorers trained on measured knockdown data fill that gap. OligoFormer [1] is the current reference point and was introduced in Lecture 2 as a new deep-learning siRNA design tool. It combines thermodynamic parameters, pre-trained RNA language-model embeddings and a convolution, BiLSTM and Transformer encoder, and is trained on experimental datasets. The Part 2 model here borrows its central idea, a sequence encoder fused with numeric thermodynamic features, at a much smaller scale, and the [model architecture](#model-architecture) section sets the two side by side.

### Why influenza hemagglutinin

Hemagglutinin is the surface protein influenza uses to enter cells, and a long-standing antiviral target. The gene is 1,752 nt, which yields only 1,732 candidate 21-mers: small enough to enumerate exhaustively, fold in full with ViennaRNA and inspect candidate by candidate.

## Repository layout

```
ai-rna-workshop/
├── README.md
├── LICENSE                                              # MIT
├── requirements.txt
├── notebooks/
│   ├── project/
│   │   └── siRNA_design_pipeline_influenza_HA.ipynb     # the project: Parts 1 and 2, with saved outputs
│   ├── supporting/                                      # workshop exercises on labelled datasets
│   │   ├── hu_dataset_features_xgboost.ipynb
│   │   ├── hu_feature_engineering.ipynb
│   │   ├── ensirna_feature_extraction.ipynb
│   │   └── biopython_blast_offtarget_demo.ipynb
│   └── workshop_examples/                               # instructors' hands-on notebooks and tutorials
├── data/
│   ├── sequence.fasta                                   # CY121680.1, influenza A H1N1 HA gene
│   ├── Hu.csv                                           # siRNA efficacy dataset
│   └── patent_ENsiRNA.csv                               # patent siRNA efficacy set
├── results/
│   ├── final_siRNA_candidates.csv                       # the 389 filtered, rule-ranked siRNAs
│   ├── filter_log.csv                                   # candidates removed at each filter step
│   ├── model_scores_cpu_rerun.csv                       # Transformer scores for all 1,732 candidates
│   └── figures/                                         # result figures used in this README
├── docs/
│   ├── problem_statement/GROUP_ACTIVITY_siRNA_design.pdf
│   ├── AI-RNA_Workshop_Schedule.pdf
│   └── instructor_slides/                               # lecture slides from the five days
└── assets/                                              # pipeline, architecture and repository diagrams, background figures
```

The main notebook runs from top to bottom:

| Section | Contents |
|---|---|
| Setup | Dependencies, seeds, paths |
| 1-2 | Retrieve CY121680.1, generate 1,732 candidate 21-mers |
| 3 | Feature engineering: sequence, thermodynamic, structural |
| 4 | Six-step rule filter, ranking, exported candidate list |
| Part 2 | Transformer scorer, inference over all candidates |
| Part 2 (cont.) | SHAP explanation and comparison against the rule filter |

The supporting notebooks are the workshop exercises on the two labelled datasets, and `notebooks/workshop_examples/` holds the instructors' hands-on notebooks for reference. Every notebook reads its data through relative paths, so run each from the folder it lives in.

### How the pieces fit together

<p align="center">
  <img src="assets/repository_diagram.png" width="900" alt="Repository diagram showing the pipeline notebook, input data, learned scoring, result outputs and supporting studies">
</p>

<p align="center"><em>Repository diagram, generated with <a href="https://gitdiagram.com">GitDiagram</a>.</em></p>

The diagram groups the repository into five clusters, and the arrows show which file feeds which. Reading it from the researcher's side, everything starts at the main pipeline notebook, `siRNA_design_pipeline_influenza_HA.ipynb`.

The siRNA Design Pipeline cluster contains four boxes (21-mer enumeration, feature engineering, the six-step rule filter and accessibility ranking). They are drawn as separate stages, but they are consecutive sections of that one notebook, not separate scripts. The notebook reads the hemagglutinin sequence from the Input Data cluster (`data/sequence.fasta`) and slides a 21-nt window along it to produce the 1,732 candidates. The same notebook then writes the filtered list to `results/final_siRNA_candidates.csv`.

The Input Data cluster holds the three datasets. Only the sequence file drives the main pipeline. `Hu.csv` and `patent_ENsiRNA.csv` are labelled efficacy sets that belong to the supporting studies, which is why their arrows go to the Hu and ENsiRNA notebooks rather than into the pipeline.

The Learned Scoring cluster is the second half of the main notebook: a Transformer scorer is trained and run over every candidate, and its ranking is compared against the rule-based ranking (the "Rule vs Model Comparison" box). This is the part that depends on the pseudo-labels discussed under Limitations, so it is best read as an exploration and not as a validated predictor.

The Results Outputs cluster lists what the notebook leaves behind: the final candidate table, the per-step filter log (`filter_log.csv`), the Transformer scores for all 1,732 windows (`model_scores_cpu_rerun.csv`) and the figures in `results/figures/`. These are the saved results that the Results section of this README reports.

The Supporting Studies cluster is separate from the main pipeline. The SHAP tutorial is used to explain the Transformer's inputs, and the BLAST demo shows how an off-target check would be run. The Hu feature-engineering and XGBoost notebooks study which sequence features predict efficacy on a labelled dataset, and the ENsiRNA notebook extracts features from the patent set. The NCBI sequence-retrieval hands-on from Day 1 teaches the retrieval technique that the main notebook uses to fetch the HA gene.

## Data

The pipeline itself runs on one sequence: the influenza A/California/07/2009 (H1N1) hemagglutinin gene, fetched from GenBank as FASTA and bundled as `data/sequence.fasta`. It is 1,752 nt, so the sliding window yields 1,732 candidates. No efficacy labels exist for this gene, which is the fact that shapes all of Part 2.

Two labelled siRNA datasets came with the workshop and are used in the supporting notebooks.

| Dataset | Size | Contents |
|---|---|---|
| `Hu.csv` | 2,361 siRNA-mRNA pairs; 2,196 usable after removing 165 rows with unknown bases | Measured efficacy as a continuous `label` in [0, 1], a balanced binary class `y` (1,187 / 1,174), a 57-nt mRNA window per pair, and 24 packed thermodynamic values |
| `patent_ENsiRNA.csv` | 232 siRNAs, efficacy 0 to 0.888 | Antisense and sense strands, host mRNA, target position, measured efficacy |

| Efficacy label | Binary class |
|---|---|
| ![Hu.csv label distribution](results/figures/hu_label_distribution.png) | ![Hu.csv class distribution](results/figures/hu_class_distribution.png) |

## Methodology

### 1. Generate the candidates

The HA sequence is read from `data/sequence.fasta`, or fetched from NCBI with Biopython if the file is absent, converted from DNA to RNA, and scanned with a 21-nt window moving one base at a time. Every candidate is a target site on the mRNA, and its antisense (guide) strand is the reverse complement.

### 2. Engineer the features

<p align="center">
  <img src="assets/feature_groups.png" width="900" alt="The three feature families computed for every candidate">
</p>

Target accessibility deserves a note because it is a property of position, not of the 21-mer itself. It is the fraction of unpaired bases inside the candidate's window in the minimum-free-energy fold of the entire 1,752-nt mRNA (−451.8 kcal/mol, with 746 nucleotides unpaired), and it carries the largest weight in the final ranking.

### 3. Filter through six ordered rules

| Step | Rule | Biological rationale |
|---|---|---|
| 1 | No poly-nucleotide runs or highly repetitive motifs | Low-complexity guides bind promiscuously |
| 2 | 0.30 ≤ GC ≤ 0.60 | Too low binds weakly; too high resists unwinding |
| 3a | Antisense 5′ base is A or U | Biases strand selection toward the guide strand |
| 3b | Under 75% GC in the first 4 nt of the antisense strand | Avoids an over-tight 5′ end |
| 4 | Duplex energy within the 20th-80th percentile (−38.0 to −30.9 kcal/mol) | Excludes both extremes of binding affinity |
| 5 | Seed appears at most 3 times in the library, unique target site, non-low-complexity seed | Proxy for off-target risk |

<p align="center">
  <img src="assets/filter_funnel.png" width="760" alt="Filter funnel from 1,732 to 389 candidates">
</p>

The survivors are ranked by `0.50 × accessibility + 0.30 × GC-centre score (peak at 45% GC) + 0.20 × stability score` and written to [`results/final_siRNA_candidates.csv`](results/final_siRNA_candidates.csv).

### 4. Score with a Transformer

No experimental efficacy exists for influenza HA siRNAs, so the Part 2 model is trained on a pseudo-label: a candidate is positive if `target_accessibility − |delta_G_Norm − median|` falls in the top 30%. The model is trained for 10 epochs with AdamW (learning rate 1e-3) and binary cross-entropy on a random 80/20 split of the 389 filtered candidates, then used to score all 1,732. The Part 2 results have to be read against this label choice, which is discussed under [limitations](#limitations).

### 5. Explain and compare

A random-forest surrogate is fitted to the model's own scores and analysed with SHAP's TreeExplainer on a 240-row sample, giving a feature ranking for a model that is otherwise opaque. The model's top and bottom score quartiles are then cross-tabulated against rule-pass and rule-fail to locate the disagreements.

### 6. Supporting experiments on labelled data

`hu_dataset_features_xgboost.ipynb` builds sequence, composition, RNAfold and duplex features for `Hu.csv`, runs exploratory analysis and fits XGBoost for both regression and classification. `hu_feature_engineering.ipynb` unpacks the 24 thermodynamic values and one-hot encodes the sequences. `ensirna_feature_extraction.ipynb` builds a 232 × 112 feature matrix for the patent set. `biopython_blast_offtarget_demo.ipynb` shows how a 21-mer is BLASTed against human RefSeq RNA with a short-sequence configuration (word size 7, E-value 1000).

## Model architecture

OligoFormer [1] has three parts. A thermodynamic module computes free-energy and composition parameters. A pre-trained RNA language model (RNA-FM) embeds each sequence in 640 dimensions. An Oligo encoder, separate and unshared for the siRNA and the mRNA, passes those embeddings through a 2D convolution, max and average pooling, a BiLSTM and a two-layer multi-head Transformer encoder. The three feature groups are concatenated with equal weight in a late-fusion design and an MLP predicts efficacy, trained on the Huesken, Takayuki and Mixset experimental datasets. The code is at [github.com/lulab/OligoFormer](https://github.com/lulab/OligoFormer).

The model in this notebook keeps the central idea, a sequence encoder fused with numeric thermodynamic features, and drops everything that needs pre-training or extra depth: no RNA-FM, no convolution, no BiLSTM, and a single shared encoder for both sequences.

<p align="center">
  <img src="assets/model_architecture.png" width="950" alt="OligoFormer compared with the model used in this project">
</p>
<p align="center"><sub>Left: OligoFormer as described by Bai et al. [1], redrawn from the paper's description. Right: the model implemented in this notebook.</sub></p>

Each 21-nt sequence is tokenised over {A, U, G, C, pad} and embedded in 128 dimensions with sinusoidal positional encoding, then passed through two Transformer encoder layers with 8 attention heads and a 512-wide feed-forward block, and mean-pooled over positions with padding masked out. The same encoder weights process the siRNA and its target window. In parallel, the 148 numeric features go through layer normalisation, a linear projection to 128 dimensions, a GELU and dropout. The three 128-dimensional vectors are concatenated into 384 dimensions, and a three-layer MLP (384 → 256 → 64 → 1) produces a logit that a sigmoid turns into the model score.

## Results

Numbers come from the saved outputs of the original workshop run, with a CPU re-run of the cleaned notebook (seed 42) reported alongside wherever the two differ.

| Stage | Outcome |
|---|---|
| Candidate generation | 1,732 21-mers from a 1,752-nt gene |
| Feature engineering | About 150 features per candidate; mRNA fold −451.8 kcal/mol, 746 nt unpaired |
| Rule filter | **389 candidates (22.5%)**, reproduces exactly on re-run |
| Top-ranked guide | `ACGUGCAUGGAAAGUGUCAAA`, score 0.876, accessibility 0.71 |
| Transformer scorer | 0.717 (original) and 0.752 (re-run) validation accuracy, against a ~70% majority baseline |
| Model vs. rules | 375 of the model's top 433 rejected by the filter (324 on re-run) |
| XGBoost on `Hu.csv` | R² 0.411, accuracy 0.734; strongest feature is the 5′ A/U rule |

### The rule-based pipeline

The six filters cut 1,732 candidates to 389. Sequence quality removes the most (556), followed by the 5′ A/U rule (455), and the remaining four together remove 332.

<p align="center">
  <img src="results/figures/filter_pipeline_counts.png" width="900" alt="Candidates remaining and removed at each filter step">
</p>

| Step | Rule | Before | After | Removed | Pass rate |
|---|---|---:|---:|---:|---:|
| 1 | Sequence quality | 1,732 | 1,176 | 556 | 67.9% |
| 2 | GC 30-60% | 1,176 | 1,062 | 114 | 90.3% |
| 3a | Antisense 5′ A/U | 1,062 | 607 | 455 | 57.2% |
| 3b | No strong 5′ GC | 607 | 576 | 31 | 94.9% |
| 4 | Moderate duplex energy | 576 | 469 | 107 | 81.4% |
| 5 | Specificity proxy | 469 | 389 | 80 | 82.9% |

The selected set sits inside the GC window by construction, and the feature distributions show how stability and accessibility shift between all candidates and the selected ones.

| GC content, all vs. selected | Feature distributions, all vs. selected |
|---|---|
| ![GC content distribution](results/figures/gc_content_distribution.png) | ![Feature distributions](results/figures/feature_distributions_all_vs_selected.png) |

The five top-ranked guides, from [`results/final_siRNA_candidates.csv`](results/final_siRNA_candidates.csv):

| Rank | Candidate (target-site 21-mer) | Position | GC | Accessibility | Duplex energy (kcal/mol) | Score |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `ACGUGCAUGGAAAGUGUCAAA` | 1490 | 0.43 | 0.71 | −35.0 | 0.876 |
| 2 | `AUAACAUUCGAAGCAACUGGA` | 788 | 0.38 | 0.81 | −33.2 | 0.844 |
| 3 | `UAACAUUCGAAGCAACUGGAA` | 789 | 0.38 | 0.81 | −33.1 | 0.844 |
| 4 | `CACGUGCAUGGAAAGUGUCAA` | 1489 | 0.48 | 0.67 | −36.7 | 0.836 |
| 5 | `AACAUUCGAAGCAACUGGAAA` | 790 | 0.38 | 0.81 | −32.7 | 0.826 |

Mapping the selection back onto the gene shows what the filter does geometrically. Accessibility varies widely along the mRNA, the 389 selected sites avoid the structured troughs, and the top-ranked guides cluster at accessible peaks near nucleotides 735, 790, 908 and 1,490. The model's top quartile (bottom track, CPU re-run) covers a different and broader set of regions.

<p align="center">
  <img src="results/figures/candidate_sites_along_gene.png" width="950" alt="Accessibility along the HA gene, rule-selected sites and the model's top quartile">
</p>

### The Transformer scorer

| Run | Device | Final validation accuracy | Trajectory |
|---|---|---:|---|
| Original workshop run | GPU, no seed | 0.717 | Epochs 6-10: 0.709, 0.724, 0.724, 0.760, 0.717 |
| CPU re-run, cleaned notebook | CPU, seed 42 | 0.752 | Flat at 0.709 for epochs 1-7, then 0.744, 0.717, 0.752 |

The pseudo-label marks 30% of candidates positive, so predicting the negative class every time already scores about 70%. The flat 0.709 across the first seven epochs of the re-run is exactly that, and both runs finish within a few points of it on a validation set of roughly 78 sequences. The scores themselves are strongly right-skewed: most candidates score between 0.05 and 0.25, and only a thin tail passes 0.4.

| Training and validation curves | Score distribution over all candidates |
|---|---|
| ![Training curves](results/figures/training_curves.png) | ![Score distribution](results/figures/efficacy_score_distribution.png) |

### Model against rules

<p align="center">
  <img src="results/figures/rule_vs_model_overlap.png" width="840" alt="Overlap between the model's top quartile and the rule filter">
</p>

| | Original run | CPU re-run |
|---|---:|---:|
| Sequences in the model's top quartile | 433 | 433 |
| of which the rule filter rejects | 375 | 324 |
| Rule-passing sequences in the model's bottom quartile | 78 | 76 |
| Mean GC, top 25 picks vs. all candidates | 0.234 vs. 0.406 | 0.341 vs. 0.406 |
| Mean accessibility, top 25 vs. all candidates | 0.571 vs. 0.421 | 0.505 vs. 0.421 |

The scatter of score against GC content makes the pattern plain: high scores occur only at low GC content, and every candidate above about 50% GC scores below 0.3, straight through the 30% floor the rules impose. In the original run the top picks are near-identical sliding-window neighbours around `AGCUUCUACAAAAAUUUAAUA` (score 0.73), A-rich guides the filter rejects outright. In the re-run the top pick changed to `GCAUUCACCAUCCAUCUACUA` (score 0.68), so the ranking does not survive a change of seed and device.

| Model score vs. GC content | Top 12 scored candidates |
|---|---|
| ![Score vs GC](results/figures/gc_vs_model_score.png) | ![Top 12](results/figures/top12_model_scores.png) |

SHAP on the random-forest surrogate agrees with the scatter. In the original run the largest mean absolute values belong to `count_A` and `sirna_A_count` (the same quantity computed twice), followed by GC skew and the position features. In the re-run GC skew, AU skew and G counts lead. Mean absolute SHAP values stay below 0.05 in both runs.

| SHAP feature importance | SHAP summary |
|---|---|
| ![SHAP bar](results/figures/shap_feature_importance_bar.png) | ![SHAP summary](results/figures/shap_summary.png) |

### Supervised baseline on real labels

XGBoost on 42 selected features of the 2,361 `Hu.csv` pairs, with a random 80/20 split (473 test rows), gives R² 0.411 (MSE 0.0135) for efficacy regression and 0.734 accuracy for the balanced binary task, with precision and recall between 0.71 and 0.76 in both classes. Its most important feature by a wide margin is whether the 5′ base is A or U, which is step 3a of the rule filter arrived at independently from measured data.

<p align="center">
  <img src="results/figures/hu_xgboost_feature_importance.png" width="680" alt="XGBoost feature importance on Hu.csv">
</p>

## Discussion

The rule-based pipeline is the part that holds up. Every step is justified, its effect is measured, and a fresh run reproduces the counts and the ranking exactly. The independent confirmation from `Hu.csv` matters more than it first appears: trained on measured knockdown efficacy and given 42 features to choose from, XGBoost gave the 5′ A/U feature about a quarter of its total importance, over four times that of any other feature, the same mechanism the filter applies in step 3a. A rule derived from strand-selection thermodynamics and a tree ensemble fitted to experimental data converged on the same signal.

The Transformer scorer failed, and the way it failed is the useful result. Its scores fall as GC content rises, so its top picks are A-rich sequences that the filter rejects, 375 of 433 in the original run. This follows directly from the pseudo-label: the label rewards target accessibility, accessibility is the fraction of unpaired bases, and A/U-rich windows pair less, so the model learned the proxy rather than anything about silencing. SHAP agrees, placing adenine counts at the top. The deeper issue is circularity. `target_accessibility` and `delta_G_Norm` generate the label and are also fed to the model as inputs, so a high score measures self-consistency rather than predictive skill. That accuracy still sits within a few points of the 70% majority baseline says the model could not reliably recover even its own label from 389 heavily overlapping sequences.

Instability is the third symptom. Two runs of the same architecture produced different top-ranked guides and different SHAP drivers. For a classifier this close to its baseline, on a validation set of 78 near-duplicate sequences, that is what one would expect, and it is a reason to report ranking stability alongside accuracy whenever a model is used to prioritise candidates.

Taken together, the honest claim is a transparent, reproducible design pipeline plus a negative result about learned scoring without labels. The learned part is not useless in principle, as the `Hu.csv` baseline reaching R² 0.41 on real efficacy shows, but it needs real labels to be worth anything.

## Limitations

- No experimental validation exists for the influenza candidates, so neither the rule-based ranking nor the model score has been checked against measured knockdown.
- The Part 2 label is derived from `target_accessibility` and `delta_G_Norm`, which are also model inputs, so validation accuracy partly measures how well the model recovers its own label. The notebook's "Predicted Efficacy" column is a model score, not efficacy.
- Accuracy sits within a few points of the 70% majority-class rate on about 78 validation sequences, and neighbouring candidates overlap by 20 nucleotides, so a random split places near-duplicates in both training and validation.
- Each candidate is its own target site, so the target window given to the Transformer is the same string as the siRNA input and the second branch adds no independent information.
- Candidates are sense (target-site) sequences. Seed features, the one-hot encoding and the seed-match count are computed on the candidate rather than on its reverse complement, and `delta_G` is a crude forward-complementarity proxy rather than a binding energy. The ViennaRNA duplex energy and the 5′-end rules do use the antisense strand.
- The specificity step checks seed and site uniqueness only within this gene. No candidate was screened against human transcripts, and the BLAST notebook demonstrates the method on a hypothetical sequence.
- The original Part 2 run used a GPU without a fixed seed. The notebook now sets seeds, but its saved outputs come from that run and a CPU re-run gives different scores, so Part 2 numbers should be averaged over several seeds.
- The XGBoost evaluation uses a random split of overlapping windows and may be optimistic.
- Everything applies to one strain and one gene, and viral variation and escape mutations are not addressed.

## Conclusion

A GenBank accession goes in, and a ranked shortlist of 389 siRNA candidates for influenza A H1N1 hemagglutinin comes out, with every filter justified, its effect measured and the whole thing reproducible from the bundled sequence. The learned half is a cautionary result: a Transformer trained on a heuristic label stays at the majority-class baseline, reorders its own top picks between runs, and prefers precisely the guides that strand-selection and GC rules reject. The one place where a model and the rules did agree, XGBoost on measured efficacy singling out the 5′ A/U feature, is also the one place where real labels were available. That is the lesson worth keeping: the structure of the label decides what a model learns, and without measured knockdown data a scorer on this problem can only rediscover the heuristic it was built from.

## Future work

- Re-run Part 2 across several seeds, reporting the mean and spread of AUROC against the majority-class baseline rather than a single accuracy.
- Remove `target_accessibility`, `delta_G_Norm` and the position features from the model inputs, or switch to a label that does not share them, and split training and validation by genomic region instead of randomly.
- Train the scorer on `Hu.csv`, where real efficacy labels exist, evaluate it on held-out pairs, and only then apply it to the influenza candidates.
- Compute seed and structural features on the antisense strand, and replace the forward-complementarity proxy with a proper duplex binding energy.
- BLAST the final top guides against human RefSeq RNA and fold real off-target counts into the specificity step.
- Try pre-trained RNA embeddings or the published OligoFormer as a stronger scorer, and extend the pipeline across influenza strains and segments to look for conserved target sites.

## Quickstart

```bash
git clone https://github.com/anvesh-lankala/ai-rna-workshop.git
cd ai-rna-workshop
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd notebooks/project
jupyter lab siRNA_design_pipeline_influenza_HA.ipynb
```

The notebook reads `../../data/sequence.fasta` and writes to `../../results/`. If the FASTA file is missing, set `ENTREZ_EMAIL` to your own address so the sequence can be downloaded from NCBI. The Transformer uses a GPU when one is available and falls back to CPU otherwise, and ten epochs on 389 sequences take well under a minute on a laptop CPU. `pip install ViennaRNA` provides the Python module `RNA`; if the wheel fails on your platform, use `conda install -c bioconda viennarna`. Run the notebooks in `notebooks/supporting/` from their own folder.

## Citation

```bibtex
@misc{lankala2026sirnadesign,
  author       = {Lankala, Anvesh},
  title        = {Computational siRNA Design for Influenza A (H1N1) Hemagglutinin},
  year         = {2026},
  note         = {AI-Driven RNA Therapeutics workshop; advisors: Adi Idris and Kamanasish Bhattacharjee},
  publisher    = {GitHub},
  howpublished = {\url{https://github.com/anvesh-lankala/ai-rna-workshop}}
}
```

## References

1. Y. Bai, H. Zhong, T. Wang and Z. J. Lu, "OligoFormer: an accurate and robust prediction method for siRNA design," *Bioinformatics*, 40(10), btae577, 2024. [doi:10.1093/bioinformatics/btae577](https://doi.org/10.1093/bioinformatics/btae577) · [code](https://github.com/lulab/OligoFormer)
2. S. M. Elbashir, J. Harborth, W. Lendeckel, A. Yalcin, K. Weber and T. Tuschl, "Duplexes of 21-nucleotide RNAs mediate RNA interference in cultured mammalian cells," *Nature*, 411, 494-498, 2001.
3. A. Reynolds, D. Leake, Q. Boese, S. Scaringe, W. S. Marshall and A. Khvorova, "Rational siRNA design for RNA interference," *Nature Biotechnology*, 22, 326-330, 2004.
4. K. Ui-Tei, Y. Naito, F. Takahashi, et al., "Guidelines for the selection of highly effective siRNA sequences for mammalian and chick RNA interference," *Nucleic Acids Research*, 32, 936-948, 2004.
5. D. Huesken, J. Lange, C. Mickanin, et al., "Design of a genome-wide siRNA library using an artificial neural network," *Nature Biotechnology*, 23, 995-1001, 2005.
6. R. Lorenz, S. H. Bernhart, C. Höner zu Siederdissen, et al., "ViennaRNA Package 2.0," *Algorithms for Molecular Biology*, 6, 26, 2011.
7. P. J. A. Cock, T. Antao, J. T. Chang, et al., "Biopython: freely available Python tools for computational molecular biology and bioinformatics," *Bioinformatics*, 25, 1422-1423, 2009.
8. A. Vaswani, N. Shazeer, N. Parmar, et al., "Attention is all you need," *NeurIPS*, 30, 2017.
9. S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," *NeurIPS*, 30, 2017.
10. T. Chen and C. Guestrin, "XGBoost: a scalable tree boosting system," *KDD*, 785-794, 2016.
11. GenBank accession CY121680.1: Influenza A virus (A/California/07/2009(H1N1)) hemagglutinin (HA) gene, complete cds. [NCBI](https://www.ncbi.nlm.nih.gov/nuccore/CY121680.1)
12. Workshop materials: A. Idris (Lectures 1 and 2, Day 3 and Day 5), K. Bhattacharjee (Day 2 and Day 4), S. Deb (applied AI overview) and the Day 5 group-activity brief, in [`docs/`](docs/).

## License

Code and notebooks are released under the [MIT License](LICENSE). The lecture slides in `docs/instructor_slides/`, the problem statement in `docs/problem_statement/`, the notebooks in `notebooks/workshop_examples/` and the two slide figures reproduced in this README remain the property of the workshop instructors and are included for reference and explanation only.
