# Computational siRNA Design for Influenza A (H1N1) Hemagglutinin

> Built during the five-day workshop *AI-Driven RNA Therapeutics: From Data to Drug Design* (in person, 23-27 March 2026). Workshop instructors and advisors: Dr. Adi Idris (Queensland University of Technology) and Dr. Kamanasish Bhattacharjee.

An siRNA is a short RNA duplex, 21 nucleotides long, that switches off one chosen gene. Because the drug is defined entirely by its sequence, it is an appealing way to attack a virus. The difficulty is choosing the sequence. Even a single 1.75 kb viral gene offers 1,732 overlapping 21-nucleotide candidates, and most of them are poor: they fold back on themselves, bind their target too weakly or too tightly, lead the cell to keep the wrong strand, or sit in a stretch of the mRNA that is already tied up in its own structure and cannot be reached. Many of these failures can be recognised from biology alone, so there is little point in sending every candidate to a heavy model or to the lab.

This project tackles that problem for the influenza A (H1N1) hemagglutinin gene in two stages. The first stage is a carefully designed filter. Starting from the GenBank sequence, it lists all **1,732 candidate 21-mers**, computes about **150 sequence, thermodynamic and structural features** for each, and applies a six-step filter in which every rule has a biological reason. That leaves **389 candidates (22.5%)**, ranked by target accessibility, GC balance and duplex stability. The second stage is a Transformer scorer, inspired by OligoFormer, that works on this shortlist to pick out the best candidates. Narrowing the pool first is what allows a model like this, and a more complex one in future, to run on a few hundred sequences and not on every possible window. Because no measured efficacy exists for this gene, the model can only learn from a heuristic label, and the README is open about how far its scores can be trusted.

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

The workshop's closing activity asked for an end-to-end siRNA design pipeline for a viral mRNA. The pipeline retrieves the sequence from NCBI GenBank, generates every 21-nucleotide candidate with a sliding window that moves one base at a time, computes sequence, thermodynamic and structural features, and passes the candidates through an ordered and justified set of filters to produce a ranked final list. The goal of that first part is to reduce the candidate pool to a small, well-chosen shortlist using hard filter rules. A second part then applies an AI model to the shortlist to find the best candidates, and asks for the model to be explained with SHAP. The full brief is in [`docs/problem_statement`](docs/problem_statement/GROUP_ACTIVITY_siRNA_design.pdf).

### Why the filters have to be designed carefully

The point of filtering is to shrink the search space, which only helps if the filters do not throw away good candidates, so they have to be designed carefully. Each rule therefore stands for a mechanism, not just a cut-off. GC content between 30% and 60% keeps the duplex from being too weak to hold together or too stable to unwind. An A or U at the 5′ end of the antisense strand makes it more likely that the silencing complex keeps the correct strand. Long single-nucleotide runs and repetitive motifs give guides that bind promiscuously. A moderate binding energy avoids both extremes of affinity, and the seed region (guide positions 2-8) should not be shared with unintended transcripts. Passing all of these is still not enough, because a site buried inside the mRNA's own secondary structure is hard to reach. Accessibility therefore has to be computed from a fold of the whole 1,752-nt molecule, not from the 21-mer on its own.

### The goal: a small, well-chosen shortlist

A model, or a lab experiment, is only practical on a limited number of candidates, and the more sophisticated the model, the more that limit matters. Hard filter rules grounded in siRNA biology remove the candidates that are clearly unsuitable, so the model can be more complex and still only has to examine a few hundred sequences, and it can concentrate on telling good candidates from merely acceptable ones. Here the filters take 1,732 candidates to 389 (a 77.5% reduction), and the Transformer then works on that shortlist. How far the Transformer's scores can be trusted is a separate question, and the Results section answers it.

## Motivation and background

### How an siRNA silences a gene

RNA interference lets a short double-stranded RNA steer a protein complex to one specific transcript and destroy it. The siRNA duplex is 21 nucleotides long with two-nucleotide overhangs at the 3′ ends, and it is loaded into the RNA-induced silencing complex (RISC). Inside RISC, the Argonaute protein AGO2 unwinds the duplex, keeps the guide (antisense) strand and discards the passenger (sense) strand. The guide then pairs with a complementary stretch of the target mRNA, which is cleaved and degraded, so the protein is never made.

<p align="center">
  <img src="assets/lecture_sirna_structure_and_risc_mechanism.png" width="820" alt="siRNA duplex structure and the RISC silencing mechanism">
</p>
<p align="center"><sub>The siRNA duplex, strand selection by AGO2 and target cleavage inside RISC. Slide from Lecture 1 (A. Idris), workshop materials.</sub></p>

### Why choosing the sequence is hard

Which strand becomes the guide is decided by thermodynamics, not by any deliberate choice of the cell. The weakly paired end of the duplex unwinds first, so an A/U-rich 5′ end on the antisense strand makes it the strand that is kept. Off-target silencing is driven mainly by the seed region, so a guide that shares its seed with unrelated transcripts acts like a microRNA and can knock down genes nobody meant to touch. Secondary structure in the target can hide an otherwise good site, and some sequence motifs can trigger the innate immune response. The design rules below follow from these mechanisms and form the backbone of the filter in this project.

<p align="center">
  <img src="assets/lecture_sirna_design_rules_summary.png" width="820" alt="Summary of siRNA sequence design rules">
</p>
<p align="center"><sub>Features an siRNA should have, features to avoid, and where on the target mRNA to aim. Slide from Lecture 2 (A. Idris), which credits <a href="https://doi.org/10.1007/s40259-022-00549-3">doi:10.1007/s40259-022-00549-3</a>.</sub></p>

### Where learned models come in

Rule sets are transparent, which makes them a good first stage, but they are coarse. They accept or reject candidates and say little about which of the accepted ones is best. A learned scorer applied to the filtered shortlist can fill that gap, and because the shortlist is small, the scorer can afford to be more complex. OligoFormer [1], introduced in Lecture 2, is a recent deep-learning tool for siRNA design. It combines thermodynamic parameters with embeddings from a pre-trained RNA language model, passes them through a convolution, BiLSTM and Transformer encoder, and is trained on experimental datasets. The model in Part 2 follows the filter and borrows OligoFormer's central idea, a sequence encoder fused with numeric thermodynamic features, at a much smaller scale. The [model architecture](#model-architecture) section compares the two.

### Why influenza hemagglutinin

Hemagglutinin is the surface protein that influenza uses to enter host cells, which has long made it an antiviral target. The gene is 1,752 nt long and gives only 1,732 candidates. That is small enough to list every candidate, fold the whole mRNA with ViennaRNA and inspect the candidates one by one.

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
| Part 2 (cont.) | SHAP explanation and cross-check against the rule filter |

The supporting notebooks are the workshop exercises on the two labelled datasets, and `notebooks/workshop_examples/` holds the instructors' hands-on notebooks for reference. Every notebook reads its data through relative paths, so run each from the folder it lives in.

### How the pieces fit together

<p align="center">
  <img src="assets/repository_diagram.png" width="900" alt="Repository diagram showing the pipeline notebook, input data, learned scoring, result outputs and supporting studies">
</p>

<p align="center"><em>Repository diagram, generated with <a href="https://gitdiagram.com">GitDiagram</a>.</em></p>

The diagram groups the repository into five clusters, and its arrows show which file feeds which. Everything starts from the main notebook, `siRNA_design_pipeline_influenza_HA.ipynb`.

The siRNA Design Pipeline cluster has four boxes: 21-mer enumeration, feature engineering, the six-step rule filter and accessibility ranking. They look like separate stages, but they are consecutive sections of that one notebook, not separate scripts. The notebook reads the hemagglutinin sequence from the Input Data cluster (`data/sequence.fasta`), slides a 21-nt window along it to produce the 1,732 candidates, and writes the filtered list to `results/final_siRNA_candidates.csv`.

The Input Data cluster holds the three datasets, but only the sequence file drives the main pipeline. `Hu.csv` and `patent_ENsiRNA.csv` are labelled efficacy sets used by the supporting studies, which is why their arrows lead to the Hu and ENsiRNA notebooks and not into the pipeline.

The Learned Scoring cluster is the second half of the main notebook. A Transformer scorer is trained on the filtered candidates and then run over all candidates, and a final box checks its ranking against the rule-based one. This part depends on the pseudo-labels described under [Limitations](#limitations), so it is best read as an exploration, not as a validated predictor.

The Results Outputs cluster lists what the notebook produces: the final candidate table, the per-step filter log (`filter_log.csv`), the Transformer scores for all 1,732 windows (`model_scores_cpu_rerun.csv`) and the figures in `results/figures/`. The [Results](#results) section reports these saved outputs.

The Supporting Studies cluster sits apart from the main pipeline. The SHAP tutorial explains the Transformer's inputs, and the BLAST demo shows how an off-target check would be run. The Hu feature-engineering and XGBoost notebooks study which sequence features predict efficacy on a labelled dataset, and the ENsiRNA notebook extracts features from the patent set. The Day 1 NCBI retrieval hands-on teaches the technique the main notebook uses to fetch the HA gene.

## Data

The main pipeline runs on a single sequence: the hemagglutinin gene of influenza A/California/07/2009 (H1N1), downloaded from GenBank as FASTA and bundled as `data/sequence.fasta`. At 1,752 nt it gives 1,732 candidates. No efficacy measurements exist for this gene, and that gap shapes everything in Part 2.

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

The HA sequence is read from `data/sequence.fasta` (or downloaded from NCBI with Biopython if the file is missing), converted from DNA to RNA and scanned with a 21-nt window that moves one base at a time. Each window is a target site on the mRNA, and its antisense (guide) strand is the reverse complement.

### 2. Engineer the features

<p align="center">
  <img src="assets/feature_groups.png" width="900" alt="The three feature families computed for every candidate">
</p>

Target accessibility needs a note, because it depends on where the site is and not only on the 21-mer itself. It is the fraction of unpaired bases inside the candidate's window in the minimum-free-energy fold of the whole 1,752-nt mRNA (−451.8 kcal/mol, with 746 nucleotides unpaired), and it carries the largest weight in the final ranking.

### 3. Filter through six ordered rules to reduce the candidate pool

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

### 4. Score the shortlist with a Transformer

There are no experimental efficacy values for influenza HA siRNAs, so the Part 2 model is trained on a pseudo-label: a candidate counts as positive if `target_accessibility − |delta_G_Norm − median|` is in the top 30%. Training runs for 10 epochs with AdamW (learning rate 1e-3) and binary cross-entropy on a random 80/20 split of the 389 filtered candidates, and the trained model then scores all 1,732. Because of this label choice, the Part 2 results should be read with the caveats listed under [limitations](#limitations).

### 5. Explain and cross-check

To see what the model relies on, a random-forest surrogate is fitted to its scores and analysed with SHAP's TreeExplainer on a 240-row sample. As a cross-check, the model was also run over all 1,732 candidates, and its top and bottom score quartiles were tabulated against rule-pass and rule-fail to see how far its preferences line up with the filter's.

### 6. Supporting experiments on labelled data

The supporting notebooks work with the labelled datasets. `hu_dataset_features_xgboost.ipynb` builds sequence, composition, RNAfold and duplex features for `Hu.csv`, explores them and fits XGBoost for both regression and classification. `hu_feature_engineering.ipynb` unpacks the 24 thermodynamic values and one-hot encodes the sequences. `ensirna_feature_extraction.ipynb` builds a 232 × 112 feature matrix for the patent set. `biopython_blast_offtarget_demo.ipynb` shows how a 21-mer is BLASTed against human RefSeq RNA with a short-sequence configuration (word size 7, E-value 1000).

## Model architecture

OligoFormer [1] has three parts. A thermodynamic module computes free-energy and composition parameters. A pre-trained RNA language model, RNA-FM, turns each sequence into a 640-dimensional embedding. An Oligo encoder, with separate (unshared) weights for the siRNA and the mRNA, passes those embeddings through a 2D convolution, max and average pooling, a BiLSTM and a two-layer multi-head Transformer encoder. The three feature groups are concatenated with equal weight (late fusion) and an MLP predicts efficacy. It was trained on the Huesken, Takayuki and Mixset experimental datasets, and its code is at [github.com/lulab/OligoFormer](https://github.com/lulab/OligoFormer).

The model in this notebook keeps the central idea, a sequence encoder fused with numeric thermodynamic features, and leaves out everything that needs pre-training or extra depth: no RNA-FM, no convolution, no BiLSTM, and a single encoder shared by both sequences.

<p align="center">
  <img src="assets/model_architecture.png" width="950" alt="OligoFormer compared with the model used in this project">
</p>
<p align="center"><sub>Left: OligoFormer as described by Bai et al. [1], redrawn from the paper's description. Right: the model implemented in this notebook.</sub></p>

Each 21-nt sequence is tokenised over {A, U, G, C, pad}, embedded in 128 dimensions with sinusoidal positional encoding and passed through two Transformer encoder layers (8 attention heads, 512-wide feed-forward block). The outputs are mean-pooled over positions, ignoring padding. The same encoder weights process both the siRNA and its target window. In parallel, the 148 numeric features pass through layer normalisation, a linear projection to 128 dimensions, a GELU and dropout. The three 128-dimensional vectors are concatenated into 384 dimensions, and a three-layer MLP (384 → 256 → 64 → 1) produces a logit, which a sigmoid turns into the model score.

## Results

The numbers below come from the saved outputs of the original workshop run. Where a CPU re-run of the cleaned notebook (seed 42) gives different values, both are shown.

| Stage | Outcome |
|---|---|
| Candidate generation | 1,732 21-mers from a 1,752-nt gene |
| Feature engineering | About 150 features per candidate; mRNA fold −451.8 kcal/mol, 746 nt unpaired |
| Rule filter | **389 candidates (22.5%)**, reproduces exactly on re-run |
| Top-ranked guide | `ACGUGCAUGGAAAGUGUCAAA`, score 0.876, accessibility 0.71 |
| Transformer scorer | 0.717 (original) and 0.752 (re-run) validation accuracy, against a ~70% majority baseline |
| Cross-check against the filter | 375 of the model's top 433 over all candidates were rejected by the filter (324 on re-run) |
| XGBoost on `Hu.csv` | R² 0.411, accuracy 0.734; strongest feature is the 5′ A/U rule |

### The rule-based pipeline

The six filters cut 1,732 candidates to 389. Sequence quality removes the most (556), followed by the 5′ A/U rule (455); the remaining four steps together remove 332.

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

By construction, the selected set lies inside the GC window. The feature distributions show how duplex stability and accessibility differ between all candidates and the selected ones.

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

Mapping the selection back onto the gene shows what the filter does along its length. Accessibility varies widely along the mRNA, the 389 selected sites avoid the structured troughs, and the top-ranked guides cluster at accessible peaks near nucleotides 735, 790, 908 and 1,490. The model's top quartile (bottom track, CPU re-run) covers a different and broader set of regions.

<p align="center">
  <img src="results/figures/candidate_sites_along_gene.png" width="950" alt="Accessibility along the HA gene, rule-selected sites and the model's top quartile">
</p>

### The Transformer scorer

| Run | Device | Final validation accuracy | Trajectory |
|---|---|---:|---|
| Original workshop run | GPU, no seed | 0.717 | Epochs 6-10: 0.709, 0.724, 0.724, 0.760, 0.717 |
| CPU re-run, cleaned notebook | CPU, seed 42 | 0.752 | Flat at 0.709 for epochs 1-7, then 0.744, 0.717, 0.752 |

The pseudo-label marks 30% of candidates as positive, so a model that predicts the negative class every time already scores about 70%. The flat 0.709 in the first seven epochs of the re-run is exactly that, and both runs finish within a few points of it on a validation set of roughly 78 sequences. The scores are strongly right-skewed: most candidates fall between 0.05 and 0.25, and only a thin tail passes 0.4.

| Training and validation curves | Score distribution over all candidates |
|---|---|
| ![Training curves](results/figures/training_curves.png) | ![Score distribution](results/figures/efficacy_score_distribution.png) |

### Cross-checking the model against the filter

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

The scatter of score against GC content shows the pattern clearly. High scores occur only at low GC content, and every candidate above about 50% GC scores below 0.3. The top 25 picks in the original run average 0.234 GC, below the 30% floor the rules impose. In that run the top picks are near-identical sliding-window neighbours around `AGCUUCUACAAAAAUUUAAUA` (score 0.73), A-rich guides the filter rejects outright. In the re-run the top pick changed to `GCAUUCACCAUCCAUCUACUA` (score 0.68), so the ranking does not survive a change of seed and device.

| Model score vs. GC content | Top 12 scored candidates |
|---|---|
| ![Score vs GC](results/figures/gc_vs_model_score.png) | ![Top 12](results/figures/top12_model_scores.png) |

SHAP on the random-forest surrogate agrees with this. In the original run, the largest mean absolute SHAP values belong to `count_A` and `sirna_A_count` (the same quantity computed twice), followed by GC skew and the position features. In the re-run GC skew, AU skew and G counts lead. Mean absolute SHAP values stay below 0.05 in both runs.

| SHAP feature importance | SHAP summary |
|---|---|
| ![SHAP bar](results/figures/shap_feature_importance_bar.png) | ![SHAP summary](results/figures/shap_summary.png) |

### Supervised baseline on real labels

XGBoost on 42 selected features of the 2,361 `Hu.csv` pairs, with a random 80/20 split (473 test rows), reaches R² 0.411 (MSE 0.0135) for efficacy regression and 0.734 accuracy for the balanced binary task, with precision and recall between 0.71 and 0.76 in both classes. Its most important feature by a wide margin is whether the 5′ base is A or U, which is step 3a of the rule filter, found here independently from measured data.

<p align="center">
  <img src="results/figures/hu_xgboost_feature_importance.png" width="680" alt="XGBoost feature importance on Hu.csv">
</p>

## Discussion

The filter does what it was built for. It cuts 1,732 candidates to 389, leaving a shortlist that the downstream model can examine in full. Every step has a reason, its effect is measured, and a fresh run reproduces the counts and the ranking exactly. The `Hu.csv` result adds independent support. Trained on measured knockdown efficacy and given 42 features, XGBoost gave the 5′ A/U feature about a quarter of its total importance, more than four times that of any other feature. That is the same mechanism the filter applies in step 3a, so a rule derived from strand-selection thermodynamics and a tree ensemble fitted to experimental data point to the same signal.

The Transformer scorer did not give trustworthy scores, and the way it fell short is informative. Its scores fall as GC content rises, so its top picks are A-rich sequences that the filter rejects: 375 of 433 in the original run. This follows from the pseudo-label. The label rewards target accessibility, which is the fraction of unpaired bases, and A/U-rich windows plausibly pair less stably, so the model most likely learned that proxy and nothing about silencing. SHAP is consistent with this, putting adenine counts at the top. There is also a circularity problem: `target_accessibility` and `delta_G_Norm` are used to build the label and are also given to the model as inputs, so a high score reflects self-consistency more than predictive skill. Validation accuracy within a few points of the 70% majority baseline suggests that the model could not even recover its own label reliably from 389 heavily overlapping sequences.

The third problem is instability. Two runs of the same architecture gave different top-ranked guides and different SHAP drivers. For a classifier this close to its baseline, evaluated on 78 near-duplicate validation sequences, that is expected, and it is a reason to report ranking stability alongside accuracy whenever a model is used to prioritise candidates.

Overall, the project delivers a transparent, reproducible filtering pipeline that produces a well-justified shortlist, and an exploratory Transformer stage that shows what learned scoring needs next. The `Hu.csv` baseline reaching R² 0.41 on real efficacy shows that learned scoring can work when measured labels exist.

## Limitations

- No experimental validation exists for the influenza candidates, so neither the rule-based ranking nor the model score has been checked against measured knockdown.
- The Part 2 label is derived from `target_accessibility` and `delta_G_Norm`, which are also model inputs, so validation accuracy partly measures how well the model recovers its own label. The notebook's "Predicted Efficacy" column is a model score, not efficacy.
- Accuracy sits within a few points of the 70% majority-class rate on about 78 validation sequences, and neighbouring candidates overlap by 20 nucleotides, so a random split places near-duplicates in both training and validation.
- Each candidate is its own target site, so the target window given to the Transformer is the same string as the siRNA input and the second branch adds no independent information.
- Candidates are sense (target-site) sequences. Seed features, the one-hot encoding and the seed-match count are computed on the candidate rather than on its reverse complement, and `delta_G` is a crude forward-complementarity proxy rather than a binding energy. The ViennaRNA duplex energy and the 5′-end rules do use the antisense strand.
- The specificity step checks seed and site uniqueness only within this gene. No candidate was screened against human transcripts, and the BLAST notebook demonstrates the method on a hypothetical sequence.
- The original Part 2 run used a GPU without a fixed seed. The notebook now sets seeds, but its saved outputs come from that run and a CPU re-run gives different scores, so Part 2 numbers should be averaged over several seeds.
- The Transformer is trained only on the 389 candidates that passed the filter, so its scores for the 1,343 rejected candidates are extrapolations to sequences it never saw during training.
- The XGBoost evaluation uses a random split of overlapping windows and may be optimistic.
- Everything applies to one strain and one gene, and viral variation and escape mutations are not addressed.

## Conclusion

This project set out to narrow the 1,732 possible 21-nucleotide siRNAs against the influenza A (H1N1) hemagglutinin gene to a shortlist small enough for a more demanding model to work through. A six-step filter built on established design rules for strand selection, GC balance, binding energy and specificity does that. It leaves 389 candidates (22.5%), the contribution of each step is logged, and the whole run reproduces from the bundled sequence. The best-ranked guides sit at accessible stretches of the mRNA near nucleotides 735, 790, 908 and 1,490, which gives a concrete set of sites to look at first. The XGBoost baseline on `Hu.csv` adds some support for the filter's logic, since measured efficacy singled out the same 5′ A/U feature that step 3a applies.

The Transformer stage is less settled. With no measured efficacy for this gene, it had to learn from a label built out of target accessibility and duplex stability, which are also among its inputs. It finished within a few points of the 70% majority baseline, changed its top picks between runs, and favoured A-rich, low-GC guides that the filter rejects. Its output is best treated as an exploratory ranking and not as a prediction of knockdown.

For anyone building on this work, the filter and the shortlist are a reasonable starting point, and the model is where the next effort belongs. The most useful next step is to train the scorer on `Hu.csv`, where measured efficacy exists, evaluate it on held-out pairs and report how stable its ranking is across seeds, and only then apply it to the 389 candidates. After that, the top guides would need a BLAST screen against human transcripts and, eventually, experimental testing.

## Future work

- Use the small shortlist to justify a heavier model. Pre-trained RNA embeddings or the published OligoFormer are much heavier than the current model, and a shortlist of a few hundred candidates is a natural place to apply them.
- Re-run Part 2 across several seeds, reporting the mean and spread of AUROC against the majority-class baseline rather than a single accuracy.
- Remove `target_accessibility`, `delta_G_Norm` and the position features from the model inputs, or switch to a label that does not share them, and split training and validation by genomic region instead of randomly.
- Train the scorer on `Hu.csv`, where real efficacy labels exist, evaluate it on held-out pairs, and only then apply it to the influenza candidates.
- Compute seed and structural features on the antisense strand, and replace the forward-complementarity proxy with a proper duplex binding energy.
- BLAST the final top guides against human RefSeq RNA and fold real off-target counts into the specificity step.
- Extend the pipeline across influenza strains and segments to look for conserved target sites.

## Quickstart

```bash
git clone https://github.com/anvesh-lankala/ai-rna-workshop.git
cd ai-rna-workshop
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd notebooks/project
jupyter lab siRNA_design_pipeline_influenza_HA.ipynb
```

The notebook reads `../../data/sequence.fasta` and writes to `../../results/`. If the FASTA file is missing, set `ENTREZ_EMAIL` to your own address so the sequence can be downloaded from NCBI. The Transformer uses a GPU when one is available and otherwise falls back to the CPU, where ten epochs on 389 sequences take well under a minute. `pip install ViennaRNA` provides the Python module `RNA`; if the wheel fails on your platform, use `conda install -c bioconda viennarna`. Run the notebooks in `notebooks/supporting/` from their own folder.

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
