# Computational Methods Overview

This document summarizes the main computational workflows implemented in this repository.

## 1. Hi-C Contact Matrices & Circular-Genome Metrics

- **Contact maps:** Iterative-correction-balanced (ICE) contact matrices are stored as merged `.cool`/`.mcool` and `.hic` files as well as independent biological replicate matrices in [`data/`](../data/).
- **Circular genomic distance:** Pairwise genomic separations on the circular bacterial chromosome are computed using shorter-arc distance, $d_{ij} = \min(|i - j|, N - |i - j|)$.
- **Replicate reproducibility:** Biological replicate concordance is evaluated by pairwise contact-matrix correlation and contact-probability decay curves $P(s)$ across circular genomic separation (`analyses/02_wt_hic_reproducibility/`).

## 2. Chromosome-Scale Segregation, Domains, Loops & 3D Ensembles

- **Circular eigenvector & saddle analysis:** Observed/expected (O/E) matrices normalized by circular $P(s)$ are eigendecomposed to extract the leading axis (`PC1`), evaluated against circular Fourier modes, synthetic $P(s)$-only negative controls, permutation nulls, and residual eigenvectors (`analyses/09_circular_eigenvector_saddle/`).
- **Chromosomal interaction domains (CIDs):** Directionality index (DI) tracks are computed across balanced matrices, and domain boundaries are validated via aggregate contact pileups, insulation metaplots, and matched random-partition permutation tests (`analyses/10_cid_directionality_validation/`).
- **Chromatin loops:** Focal chromatin loops are called with Chromosight and validated via aggregate peak analysis (APA), distance-matched random and shifted-position controls, and cross-condition comparison (`analyses/11_chromosight_loop_validation/`).
- **Compaction metrics & multi-run LorDG 3D ensembles:** Multi-replicate contact-decay, secondary-diagonal normalization, and scale-invariant $R_g$-normalized 20-run LorDG 3D structural ensembles compare wild-type and mutant chromosome organization (`analyses/12_wt_ko_compaction_metrics/`).

## 3. Multi-Omics Integration & Interaction Networks

- **High-resolution insulation & loop integration:** Uniform 1-kb and 5-kb insulation tracks across baseline and stress states are integrated with curated ChIP-seq occupancy, chromatin loops, and RNA-seq differential expression to separate direct binding-site effects from indirect remodeling and local transcriptional changes (`analyses/01_napm_insulation_loop_integration/`, `analyses/06_napm_hypoxia_delta_remodeling/`).
- **Multi-layer interaction network:** Chromatin loops, protein–DNA binding associations, operon annotations, and protein–protein interactions (PPI) are integrated to quantify centrality, multi-layer enrichment across DNA-binding proteins, and downstream consistency across validated 3D features (`analyses/03_napm_network_enrichment/`, `analyses/07_napm_binding_mechanism_ppi/`, `analyses/15_validated_feature_reevaluation/`).
- **Functional enrichment & stress cross-validation:** Differentially expressed genes and stress-response programs are evaluated via GO/KEGG over-representation, spatial remodeling profiles, and cross-condition comparisons (`analyses/04_napm_ko_go_kegg_enrichment/`, `analyses/05_stress_spatial_directionality/`, `analyses/08_stress_transcriptome_crossvalidation/`, `analyses/13_stress_oriter_signatures/`).

## 4. Coarse-Grained Polymer Modeling

- **Ring-polymer simulations:** Coarse-grained bead–spring ring-polymer models implemented in OpenMM compare candidate folding mechanisms against experimental contact maps, $P(s)$ curves, and held-out structural observables (`analyses/14_openmm_polymer_models/`).
