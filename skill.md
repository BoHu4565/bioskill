---
name: metagenome-metabolome-integration
description: "Integrate shotgun metagenomics (taxonomy, functional pathways, KOs) with untargeted metabolomics for multi-omics association analysis. Covers data harmonization, correlation networks, mediation analysis, pathway coupling, structural equation modeling, and publication figures. Use when jointly analyzing metagenome and metabolome data to discover microbe-metabolite-phenotype relationships."
allowed-tools: Read Write Edit Bash
license: MIT
metadata:
    skill-author: Academic Forge contributors
---

# Metagenome–Metabolome Integration

## Overview

This skill provides a complete workflow for integrating shotgun metagenomics data with untargeted metabolomics data. The goal is to discover statistically robust associations between microbial community composition, microbial functional potential, rumen/gut metabolites, and host phenotypes. The workflow is designed for small-to-moderate sample sizes (n = 15–100) typical of animal science and clinical microbiome studies.

## When to Use This Skill

- Jointly analyzing metagenome (taxonomy + function) and metabolome datasets
- Building microbe–metabolite association networks
- Identifying metabolites that mediate microbe–phenotype relationships
- Performing pathway-level coupling between functional metagenomics and metabolomics
- Constructing structural equation models (SEM) for multi-layer causal inference
- Creating publication-quality multi-omics figures

## Input Data Requirements

### Minimum Required

| Data Layer | Format | Description |
|-----------|--------|-------------|
| Genus/Species abundance | CSV, samples × taxa | Relative abundance (rows sum to 1) |
| Metabolite intensity | CSV, samples × metabolites | Peak area or normalized intensity |
| Sample metadata | CSV | SampleID, Group, and phenotype columns |

### Recommended Additional

| Data Layer | Format | Description |
|-----------|--------|-------------|
| KEGG KO abundance | CSV, samples × KOs | Gene-level functional annotation |
| KEGG Pathway abundance | CSV, samples × pathways | Level 3 pathway aggregation |
| Metabolite annotation | Columns in metabolite CSV | KEGG Compound ID, HMDB, chemical class |
| Differential metabolites | CSV | Pre-computed VIP, fold-change, p-value |

## Workflow

### Phase 1: Data Harmonization

```python
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

# 1. Verify sample alignment across all matrices
meta = pd.read_csv('metadata.csv')
samples = meta['SampleID'].tolist()

genus = pd.read_csv('genus_abundance.csv', index_col=0)[samples].T
metab = pd.read_csv('metabolome_matrix.csv').set_index('ID')[samples].T.astype(float)
pathway = pd.read_csv('kegg_pathway.csv', index_col=0)[samples].T

assert genus.shape[0] == metab.shape[0] == pathway.shape[0] == len(samples)

# 2. Filter low-prevalence features
# Genera: present in >50% samples AND mean relative abundance >0.1%
prev = (genus > 0).mean()
mean_ab = genus.mean()
genus_filt = genus.loc[:, (prev >= 0.5) & (mean_ab >= 0.001)]

# Metabolites: remove all-zero columns, optionally filter by annotation quality
metab_filt = metab.loc[:, metab.sum() > 0]

# 3. Transformation
# Genus: CLR (centered log-ratio) for compositional data
from scipy.stats import gmean
def clr_transform(df):
    """Centered log-ratio transform for compositional data."""
    df_pseudo = df + df[df > 0].min().min() * 0.5  # pseudocount
    gm = gmean(df_pseudo, axis=1)
    return np.log(df_pseudo.div(gm, axis=0))

genus_clr = clr_transform(genus_filt)

# Metabolites: log2 transform (if raw intensity) or use as-is (if already log-transformed)
# Check: if max/min ratio > 1000, likely needs log transform
if metab_filt.max().max() / metab_filt.min().min() > 1000:
    metab_log = np.log2(metab_filt + 1)
else:
    metab_log = metab_filt  # already transformed

# 4. Standardize for multivariate analyses
scaler = StandardScaler()
genus_sc = pd.DataFrame(scaler.fit_transform(genus_clr),
                         index=samples, columns=genus_clr.columns)
metab_sc = pd.DataFrame(scaler.fit_transform(metab_log),
                          index=samples, columns=metab_log.columns)
```

**Key decisions:**
- Use CLR for compositional microbiome data (not raw relative abundance) when doing correlations
- Use relative abundance directly for descriptive statistics and visualization
- Log-transform metabolomics intensity data if not already transformed
- Always verify sample order matches across all matrices

### Phase 2: Pairwise Association Analysis

```python
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests

def compute_associations(X, Y, method='spearman'):
    """
    Compute all pairwise associations between features in X and Y.
    Returns DataFrame with rho, p-value, and FDR.
    """
    results = []
    for x_col in X.columns:
        for y_col in Y.columns:
            rho, pval = spearmanr(X[x_col], Y[y_col])
            results.append({
                'Feature_X': x_col, 'Feature_Y': y_col,
                'Spearman_rho': rho, 'P_value': pval
            })
    df = pd.DataFrame(results)
    _, fdr, _, _ = multipletests(df['P_value'].fillna(1), method='fdr_bh')
    df['FDR'] = fdr
    return df

# Genus–Metabolite associations
gm_assoc = compute_associations(genus_sc, metab_sc)

# Filter significant
# Strategy depends on sample size:
#   n > 50: use FDR < 0.05
#   n = 20-50: use FDR < 0.1 on pre-filtered features (e.g., diff metabolites only)
#   n < 20: use raw P with effect size threshold, acknowledge limitation
```

**Multiple testing strategy for small samples (n < 30):**

When the number of tests is large relative to sample size, FDR correction on the full matrix will yield zero significant results. Use a two-step approach:

1. **Reduce the testing space first**: Only test associations between (a) genera with prevalence > 50% and (b) differential metabolites (pre-identified by univariate tests or VIP > 1)
2. **Apply FDR on the reduced set**: This dramatically improves power
3. **Report both**: FDR-significant pairs as primary evidence, raw P < 0.001 pairs as exploratory

### Phase 3: Network Construction

```python
import networkx as nx

def build_bipartite_network(assoc_df, rho_thresh=0.6, fdr_thresh=0.1):
    """Build genus-metabolite bipartite network from association results."""
    sig = assoc_df[(assoc_df['Spearman_rho'].abs() > rho_thresh) &
                    (assoc_df['FDR'] < fdr_thresh)]

    G = nx.Graph()
    for _, row in sig.iterrows():
        G.add_node(row['Feature_X'], bipartite=0, type='genus')
        G.add_node(row['Feature_Y'], bipartite=1, type='metabolite')
        G.add_edge(row['Feature_X'], row['Feature_Y'],
                    weight=abs(row['Spearman_rho']),
                    rho=row['Spearman_rho'],
                    fdr=row['FDR'])

    # Compute centrality metrics
    if len(G) > 0:
        bc = nx.betweenness_centrality(G)
        dc = nx.degree_centrality(G)
        nx.set_node_attributes(G, bc, 'betweenness')
        nx.set_node_attributes(G, dc, 'degree_centrality')

    return G, sig

# Community detection
from networkx.algorithms.community import louvain_communities
communities = louvain_communities(G, seed=42)
```

### Phase 4: Pathway Coupling Analysis

```python
def pathway_coupling(pathway_df, metab_df, metab_kegg_map,
                     diff_pathways, diff_metabolites):
    """
    Identify coupled pathways between metagenome function and metabolome.

    Two types of coupling:
    1. Shared KEGG pathways (same pathway ID enriched in both)
    2. Correlated pathways (Spearman between pathway abundance and metabolite)
    """
    # Type 1: Shared pathways via KEGG mapping
    # Map metabolites to KEGG pathways via Compound ID
    met_pathways = set()
    for met_id, kegg_cid in metab_kegg_map.items():
        if pd.notna(kegg_cid):
            # Use KEGG REST API or local mapping
            # met_pathways.update(kegg_compound_to_pathway(kegg_cid))
            pass

    mg_pathways = set(diff_pathways.index)
    shared = mg_pathways & met_pathways

    # Type 2: Correlation-based coupling
    coupling = compute_associations(pathway_df[diff_pathways.index],
                                     metab_df[diff_metabolites])

    return shared, coupling
```

### Phase 5: Mediation Analysis

```python
def mediation_test(genus_vals, metabolite_vals, phenotype_vals, n_boot=1000):
    """
    Test if metabolite mediates genus → phenotype relationship.
    Uses Baron & Kenny approach + Sobel test.
    """
    from scipy.stats import pearsonr
    import numpy as np

    # Path c: total effect (genus → phenotype)
    c_total, c_p = pearsonr(genus_vals, phenotype_vals)

    # Path a: genus → metabolite
    a, a_p = pearsonr(genus_vals, metabolite_vals)

    # Path b: metabolite → phenotype (controlling for genus)
    from sklearn.linear_model import LinearRegression
    X = np.column_stack([metabolite_vals, genus_vals])
    reg = LinearRegression().fit(X, phenotype_vals)
    b = reg.coef_[0]

    # Indirect effect
    ab = a * b

    # Sobel test
    from scipy.stats import norm
    se_a = np.sqrt((1 - a**2) / (len(genus_vals) - 2))
    se_b = np.sqrt((1 - b**2) / (len(genus_vals) - 3))
    se_ab = np.sqrt(a**2 * se_b**2 + b**2 * se_a**2)
    z = ab / se_ab
    sobel_p = 2 * (1 - norm.cdf(abs(z)))

    # Proportion mediated
    prop = (ab / c_total * 100) if c_total != 0 else 0

    return {
        'c_total': c_total, 'c_p': c_p,
        'a_path': a, 'a_p': a_p,
        'b_path': b,
        'ab_indirect': ab,
        'Sobel_z': z, 'Sobel_p': sobel_p,
        'Prop_mediated': prop
    }
```

### Phase 6: Structural Equation Modeling

```python
import semopy

def build_sem(data_df, model_spec):
    """
    Fit structural equation model.

    Typical model for metagenome-metabolome-phenotype:

    Microbe ~ Treatment
    Pathway ~ Microbe + Treatment
    Metabolite ~ Pathway + Microbe
    Phenotype ~ Metabolite + Microbe

    For multiple phenotypes, build axis-specific models:
    each phenotype gets its own microbe/pathway/metabolite latent variables.
    """
    model = semopy.Model(model_spec)
    result = model.fit(data_df)
    params = model.inspect()
    stats = semopy.calc_stats(model)
    return model, params, stats

# Latent variable construction via PCA
from sklearn.decomposition import PCA

def make_latent(df, feature_cols, name):
    """Create PC1 latent variable from feature subset."""
    valid = [c for c in feature_cols if c in df.columns]
    if len(valid) == 0:
        return np.zeros(len(df)), 0
    sc = StandardScaler()
    data = sc.fit_transform(df[valid].fillna(0))
    if data.shape[1] == 1:
        return sc.fit_transform(data).ravel(), 1.0
    pca = PCA(n_components=1).fit(data)
    pc1 = pca.transform(data).ravel()
    pc1 = sc.fit_transform(pc1.reshape(-1, 1)).ravel()  # re-standardize
    return pc1, pca.explained_variance_ratio_[0]
```

**SEM guidelines for small samples:**
- Keep observed-to-latent ratio low (< 5 latent variables per 20 samples)
- Report CFI, RMSEA, and acknowledge fit limitations
- Validate path directions against independent correlation analyses
- Use axis-specific models rather than one giant model

### Phase 7: Visualization

Follow the `scientific-visualization` skill for all figures. Key plot types:

1. **Correlation heatmap**: Pathway × Metabolite, annotated with rho and significance stars
2. **Bipartite network**: Genera (left) → Metabolites (right), colored by module
3. **Tripartite network**: Genera → Metabolites → Phenotypes, 3-column layout
4. **SEM path diagram**: Boxes for latent variables, arrows with beta coefficients
5. **PLS biplot**: Feature loadings + phenotype direction vectors
6. **Mediation bar chart**: Proportion mediated for significant paths

```python
# Unified style
import matplotlib.pyplot as plt
from style_presets import apply_publication_style
apply_publication_style('default')

# Color conventions
PHENO_COLORS = {'MilkFat': '#D55E00', 'MilkProtein': '#56B4E9', 'Lactose': '#009E73'}
POS_COLOR = '#C44E52'  # positive correlation
NEG_COLOR = '#4C72B0'  # negative correlation
HEATMAP_CMAP = 'RdBu_r'
```

## Common Pitfalls

1. **Compositionality**: Microbiome relative abundance is compositional. Use CLR transform before Pearson/Spearman, or use SparCC/SPIEC-EASI for network construction
2. **Multiple testing**: With 100 genera × 2000 metabolites = 200,000 tests, FDR will kill everything at n=24. Pre-filter to differential features first
3. **Confounding**: Treatment group is a confounder. Consider partial correlation or include group as covariate
4. **Overfitting SEM**: With n=24, you cannot fit a model with 15 free parameters. Use PCA to reduce dimensionality first
5. **Circular reasoning**: Don't use the same data to select features AND validate associations. Use independent filtering criteria (e.g., select genera by prevalence, then test associations)
6. **Metabolite annotation quality**: Many LC-MS features lack confident identification. Report annotation confidence levels and avoid over-interpreting poorly annotated metabolites

## References

- Mallick H et al. (2024) Multivariable association discovery in population-scale meta-omics studies. PLoS Comput Biol
- Noecker C et al. (2016) Metabolic model-based integration of microbiome taxonomic and metabolomic profiles. mSystems
- Jiang D et al. (2019) Microbiome multi-omics network analysis. Front Genet
- Rosshart SP et al. (2017) Wild mouse gut microbiota promotes host fitness. Cell