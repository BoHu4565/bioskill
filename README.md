# Metagenome–Metabolome Integration Skill

Integrate shotgun metagenomics (taxonomy, functional pathways, KOs) with untargeted metabolomics for multi-omics association analysis.

## Features

- **Data Harmonization**: CLR transformation for compositional microbiome data, sample alignment
- **Pairwise Association**: Spearman correlation with FDR correction, strategies for small samples
- **Network Construction**: Bipartite genus-metabolite networks, community detection
- **Pathway Coupling**: KEGG pathway mapping between metagenome and metabolome
- **Mediation Analysis**: Test if metabolites mediate microbe → phenotype relationships
- **Structural Equation Modeling**: Multi-layer causal inference with latent variables
- **Publication Figures**: Heatmaps, networks, SEM path diagrams

## Usage

This skill is designed for use with AI coding assistants (Claude, OpenClaw, etc.). Include the skill file in your project and reference it when working on multi-omics integration tasks.

## Input Requirements

- Genus/Species abundance (CSV)
- Metabolite intensity (CSV)
- Sample metadata (CSV)
- Optional: KEGG KO/Pathway abundance, metabolite annotations

## License

MIT
