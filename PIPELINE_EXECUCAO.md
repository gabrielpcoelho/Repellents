# Pipeline E Checklist De Execucao

Este documento descreve a ordem recomendada para executar o projeto, com entradas e saídas de cada etapa, para reproducibilidade.

## Visao Geral

```text
Dados brutos (SDF)
  Input_Dataset/raw_data/
    - repellent_library_hits_new_376_compounds.sdf
    - non_repellent_library_decoys_376_compounds.sdf
    - LC_AgroChemical_Insecticide_Screening_Library_376.sdf
            |
            v
[01_curation_merged_dataset.ipynb]
  - Curadoria quimica com ChEMBL Structure Pipeline
  - Standardization + parent compound extraction
  - Unificacao de classes
            |
            +--> Input_Dataset/curated_data/standardised_but_no_duplicates_removed.csv
            +--> Input_Dataset/removed_during_curation/*.csv
            +--> Input_Dataset/data_summary/preparation_summary.csv
            +--> Input_Dataset/final_dataset.xlsx
            +--> Output_Results/sdf_outputs/repellent_vs_non_repellent.sdf
            +--> Output_Results/sdf_outputs/repellent_vs_insecticide.sdf
                     |  (abas: Repellent_vs_Insecticide, Repellent_vs_NonRepellent)
                     |
      +--------------+--------------------+--------------------+
      |                                   |                    |
      v                                   v                    v
[02_histogram_analyses.ipynb]   [03_kendall_analyses.ipynb]  [04_qer_calculator_with_roc.ipynb]
  - RDKit descritores              - Correlacao Kendall        - QER + ROC
  - Estatisticas                   - Paineis DC1-DC5           - Comparacao entre datasets
  - Histogramas + Boxplots
      |                                   |                    |
      +--> Output_Results/tables/*.xlsx   +--> Output_Results/figures/Painel_*.svg
      +--> Output_Results/figures/panel_*.svg                  +--> Output_Results/figures/roc_comparison_dc2_top6.svg

[05_umap.ipynb]
  - UMAP em fingerprints MACCS
  - UMAP estrutural com SDFs de scaffold
  - UMAP em DC2 top 6 usando os CSVs do notebook 03
      +--> Output_Results/figures/umap_result_2d.svg
      +--> Output_Results/figures/umap_result_3d.svg
      +--> Output_Results/figures/umap_dc2_top6_2d.svg
      +--> Output_Results/figures/umap_dc2_top6_3d.svg
```

## Estrutura Relevante

- `env/environment.yml`: ambiente Conda com RDKit, sklearn, seaborn, umap.
- `Python_Scripts/notebooks/`: fluxo principal de execucao.
- `Input_Dataset/`: entradas e dataset consolidado.
- `Output_Results/`: artefatos finais de analise.

## Pre-Requisitos

1. Ter Conda instalado.
2. Estar na raiz do projeto: `Repellents`.
3. Ter os arquivos SDF em `Input_Dataset/raw_data/`.

## Setup Do Ambiente

1. Criar ambiente:
```bash
conda env create -f env/environment.yml
```

2. Ativar ambiente:
```bash
conda activate rdkit_repelents
```

3. (Opcional) Registrar kernel Jupyter:
```bash
python -m ipykernel install --user --name rdkit_repelents --display-name "rdkit_repelents"
```

## Ordem De Execucao Recomendada

### 1) Curadoria e consolidacao
Notebook:
- `Python_Scripts/notebooks/01_curation_merged_dataset.ipynb`

Entrada principal:
- `Input_Dataset/raw_data/repellent_library_hits_new_376_compounds.sdf`
- `Input_Dataset/raw_data/non_repellent_library_decoys_376_compounds.sdf`
- `Input_Dataset/raw_data/LC_AgroChemical_Insecticide_Screening_Library_376.sdf`

Saidas esperadas:
- `Input_Dataset/final_dataset.xlsx`
- `Input_Dataset/curated_data/standardised_but_no_duplicates_removed.csv`
- `Input_Dataset/removed_during_curation/*.csv`
- `Input_Dataset/data_summary/preparation_summary.csv`
- `Output_Results/sdf_outputs/repellent_vs_non_repellent.sdf`
- `Output_Results/sdf_outputs/repellent_vs_insecticide.sdf`

### 2) Histogramas, boxplots e estatisticas
Notebook:
- `Python_Scripts/notebooks/02_histogram_analyses.ipynb`

Entrada principal:
- `Output_Results/sdf_outputs/repellent_vs_insecticide.sdf`

Saidas esperadas:
- `Output_Results/figures/panel_overlaid_histograms_frequency.svg`
- `Output_Results/figures/panel_grouped_boxplots.svg`
- `Output_Results/tables/Repellents_statistics.xlsx`
- `Output_Results/tables/Insecticides_statistics.xlsx`
- `Output_Results/tables/Combined_statistics.xlsx`

### 3) Correlacao de Kendall
Notebook:
- `Python_Scripts/notebooks/03_kendall_analyses.ipynb`

Entrada principal:
- `Output_Results/sdf_outputs/repellent_vs_non_repellent.sdf`

Saidas esperadas:
- `Output_Results/figures/kendall_correlation_panel_dc1_dc2.svg`
- `Output_Results/figures/kendall_correlation_panel_dc3_dc4_dc5.svg`
- `Output_Results/csv_outputs/csv_registry.csv`
- `Output_Results/csv_outputs/kendall_cleaned_rdkit__repellent_vs_nonrepellent_rdkit_cleaned.csv`
- `Output_Results/csv_outputs/kendall_dc2_top6__dc2_top6_descriptors.csv`
- `Output_Results/csv_outputs/kendall_selection_diagnostics__dc2_selection_diagnostics.csv`

### 4) QER e ROC
Notebook:
- `Python_Scripts/notebooks/04_qer_calculator_with_roc.ipynb`

Entradas principais:
- `Output_Results/sdf_outputs/repellent_vs_insecticide.sdf`
- `Output_Results/csv_outputs/csv_registry.csv`

Saidas esperadas:
- `Output_Results/figures/roc_comparison_dc2_top6.svg`
- `Output_Results/csv_outputs/qer_scores_reference_repellent_vs_non_repellent.csv`
- `Output_Results/csv_outputs/qer_scores_repellent_vs_insecticide.csv`
- `Output_Results/tables/qer_auc_summary.csv`

### 5) UMAP
Notebook:
- `Python_Scripts/notebooks/05_umap.ipynb`

Entradas principais:
- `Input_Dataset/raw_data/ScaffoldAnalysis_Repellents.sdf`
- `Input_Dataset/raw_data/ScaffoldAnalysis_Insecticide.sdf`
- `Output_Results/csv_outputs/csv_registry.csv`

Saidas esperadas:
- `Output_Results/figures/umap_result_2d.svg`
- `Output_Results/figures/umap_result_3d.svg`
- `Output_Results/figures/umap_dc2_top6_2d.svg`
- `Output_Results/figures/umap_dc2_top6_3d.svg`

## Checklist Rapido

- [ ] Ambiente `rdkit_repelents` criado e ativo.
- [ ] Notebook 01 executado sem erros.
- [ ] `Input_Dataset/final_dataset.xlsx` atualizado.
- [ ] Notebook 02 executado e figuras/tabelas geradas.
- [ ] Notebook 03 executado e paineis Kendall gerados.
- [ ] Notebook 04 executado e ROC gerada.
- [ ] Notebook 05 executado e UMAP 2D/3D gerados.
- [ ] Revisao final dos artefatos em `Output_Results/`.

## Observacoes Tecnicas

- Os notebooks foram reorganizados para conter a logica principal explicitamente nas celulas.
- A curadoria do notebook 01 usa o fluxo do ChEMBL Structure Pipeline:
  - `standardizer.standardize_mol(...)`
  - `standardizer.get_parent_mol(...)`
- A ordem recomendada continua sendo `01 -> 02 -> 03 -> 04 -> 05`.
- O arquivo `README.md` atual e sucinto. Este documento pode servir de base para expandi-lo.
