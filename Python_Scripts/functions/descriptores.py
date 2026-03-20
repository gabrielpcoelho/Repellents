import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.optimize import curve_fit, OptimizeWarning
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import roc_curve, auc

from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors, Draw, Lipinski
from typing import List, Dict, Callable, Tuple, Optional, Union


# =============================================================================
# 1. CÁLCULO DE DESCRITORES
# =============================================================================

def get_descriptor_definitions() -> Dict[str, Callable]:
    """
    Retorna um dicionário com funções de cálculo de descritores 2D do RDKit.
    Também cria descritores médios para grupos Chi e Kappa.
    """
    descriptor_defs = {name: func for name, func in Descriptors._descList}

    kappa_funcs = [
        rdMolDescriptors.CalcKappa1,
        rdMolDescriptors.CalcKappa2,
        rdMolDescriptors.CalcKappa3
    ]
    descriptor_defs['Kappa_mean'] = lambda m: np.mean([f(m) for f in kappa_funcs])

    def create_mean_func(funcs):
        return lambda m: np.mean([f(m) for f in funcs])

    for prefix in ['Chi', 'Chin', 'Chiv']:
        chi_funcs = [descriptor_defs[f'{prefix}{i}'] for i in range(5) if f'{prefix}{i}' in descriptor_defs]
        if chi_funcs:
            descriptor_defs[f'{prefix}_mean'] = create_mean_func(chi_funcs)

    individual_to_remove = [f'Kappa{i}' for i in [1, 2, 3]]
    for i in range(5):
        individual_to_remove.extend([f'Chi{i}', f'Chi{i}n', f'Chi{i}v'])

    for key in individual_to_remove:
        descriptor_defs.pop(key, None)

    return descriptor_defs


def get_literature_descriptors(
    df_processed: pd.DataFrame,
    name_col: str = 'Molecule_Name',
    activity_col: str = 'Activity'
) -> Optional[pd.DataFrame]:
    """
    Seleciona o conjunto final de descritores da literatura expandido.
    """
    descriptor_cols = [
        'MW', 'LogP', 'tPSA', 'Balaban', 'Fsp3', 'EA',
        'AliphaticC', 'HBA', 'AR', 'Stereocenters'
    ]
    required_cols = [name_col, activity_col] + descriptor_cols

    if not all(col in df_processed.columns for col in required_cols):
        print("Erro: O DataFrame de entrada não contém todas as colunas de descritores necessárias.")
        missing = [c for c in required_cols if c not in df_processed.columns]
        print(f"Colunas ausentes: {missing}")
        return None

    return df_processed[required_cols].copy()


def calculate_rdkit_descriptors(
    df_original: pd.DataFrame,
    name_col: str = 'NAME',
    activity_col: str = 'Activity',
    input_col: str = 'SMILES',
    from_sdf: bool = False
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Calcula descritores 2D a partir de SMILES ou arquivos SDF.
    Retorna:
      - df_all: todos os descritores calculados
      - df_lit: subconjunto de descritores da literatura
    """
    all_descriptor_funcs = get_descriptor_definitions()

    literature_funcs = {
        'MolWt': Descriptors.MolWt,
        'MolLogP': Descriptors.MolLogP,
        'TPSA': Descriptors.TPSA,
        'BalabanJ': Descriptors.BalabanJ,
        'FractionCSP3': Descriptors.FractionCSP3,
        'NumEletronegativeAtoms': lambda m: sum(1 for x in m.GetAtoms() if x.GetAtomicNum() in [7, 8]),
        'NumAliphaticCarbons': lambda m: sum(
            1 for atom in m.GetAtoms()
            if atom.GetAtomicNum() == 6 and not atom.GetIsAromatic()
        ),
        'NumHAcceptors': Lipinski.NumHAcceptors,
        'NumAromaticRings': Descriptors.NumAromaticRings,
        'NumStereocenters': rdMolDescriptors.CalcNumAtomStereoCenters
    }
    all_descriptor_funcs.update(literature_funcs)

    records = []
    skipped_count = 0
    total_count = len(df_original)

    source_type = "arquivos SDF" if from_sdf else "SMILES"
    print(f"Iniciando cálculo de descritores 2D para {total_count} moléculas a partir de {source_type}...")

    for index, row in df_original.iterrows():
        source_data = row.get(input_col)
        mol_name = row.get(name_col, f"Mol_{index}")

        if not source_data or pd.isna(source_data):
            skipped_count += 1
            continue

        if from_sdf:
            sdf_path = str(source_data)
            if os.path.exists(sdf_path):
                try:
                    supplier = Chem.SDMolSupplier(sdf_path)
                    mol = next(iter(supplier), None)
                except Exception:
                    mol = None
            else:
                mol = None
        else:
            mol = Chem.MolFromSmiles(str(source_data))

        if mol is None:
            skipped_count += 1
            continue

        all_calculated = {}
        for name, func in all_descriptor_funcs.items():
            try:
                all_calculated[name] = func(mol)
            except Exception:
                all_calculated[name] = None

        record = {
            'Molecule_Name': mol_name,
            'SMILES': source_data,
            'Activity': row.get(activity_col)
        }
        record.update(all_calculated)
        records.append(record)

    print("\nAnálise concluída!")
    print(f"  - Total de moléculas lidas: {total_count}")
    print(f"  - Moléculas processadas com sucesso: {len(records)}")
    print(f"  - Moléculas puladas (erro de entrada): {skipped_count}")

    if not records:
        return pd.DataFrame(), pd.DataFrame()

    df_all = pd.DataFrame.from_records(records).replace([np.inf, -np.inf], np.nan).fillna(0)

    rename_map = {
        'MolWt': 'MW',
        'MolLogP': 'LogP',
        'TPSA': 'tPSA',
        'BalabanJ': 'Balaban',
        'FractionCSP3': 'Fsp3',
        'NumEletronegativeAtoms': 'EA',
        'NumAliphaticCarbons': 'AliphaticC',
        'NumHAcceptors': 'HBA',
        'NumAromaticRings': 'AR',
        'NumStereocenters': 'Stereocenters'
    }
    df_all = df_all.rename(columns=rename_map)

    df_lit = get_literature_descriptors(df_all)

    return df_all, df_lit


def generate_molecule_grid(
    df: pd.DataFrame,
    input_col: str = 'SMILES',
    from_sdf: bool = False,
    output_file: str = "molecules_grid.svg",
    n_mols: int = 16
):
    """
    Gera uma grade de moléculas a partir dos primeiros n_mols do DataFrame.
    """
    if input_col not in df.columns:
        print(f"Erro: Coluna de entrada '{input_col}' não encontrada no DataFrame.")
        return

    mols = []
    for source_data in df[input_col].head(n_mols).dropna():
        mol = None
        if from_sdf:
            sdf_path = str(source_data)
            if os.path.exists(sdf_path):
                try:
                    supplier = Chem.SDMolSupplier(sdf_path)
                    mol = next(supplier, None)
                except Exception:
                    mol = None
        else:
            mol = Chem.MolFromSmiles(str(source_data))

        if mol is not None:
            mols.append(mol)

    if not mols:
        print("Nenhuma molécula válida para gerar a imagem.")
        return

    img = Draw.MolsToGridImage(mols, molsPerRow=4, subImgSize=(200, 200), returnPNG=False)
    with open(output_file, 'w') as f:
        f.write(img.data)

    print(f"Grade de moléculas salva em: {output_file}")


# =============================================================================
# 2. LIMPEZA DOS DESCRITORES
# =============================================================================

def clean_descriptors(
    data: Union[str, pd.DataFrame],
    variance_threshold: float = 0.01,
    corr_threshold: float = 0.8,
    remove_high_corr: bool = False
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Carrega e limpa um DataFrame de descritores moleculares.

    Etapas:
    1. Remove colunas inválidas / totalmente nulas
    2. Remove linhas com NaN
    3. Remove descritores de baixa variância
    4. Opcionalmente remove descritores altamente correlacionados entre si

    Por padrão, remove_high_corr=False para não interferir na seleção
    posterior dos descritores por Kendall com a classe.
    """
    if isinstance(data, str):
        df = pd.read_csv(data)
    elif isinstance(data, pd.DataFrame):
        df = data.copy()
    else:
        raise TypeError("A entrada 'data' deve ser um caminho (str) ou DataFrame pandas.")

    df_clean = df.copy()
    removal_report = []

    id_candidates = ["smiles", "SMILES", "Molecule_Name", "NAME", "Name", "Label", "Activity"]
    id_cols = {}

    for col_name in id_candidates:
        if col_name in df_clean.columns:
            id_cols[col_name] = df_clean.pop(col_name)

    for col in df_clean.columns:
        df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')

    cols_before_nan = set(df_clean.columns)
    df_clean = df_clean.dropna(axis=1, how='all')
    df_clean = df_clean.select_dtypes(include=np.number)
    cols_after_nan = set(df_clean.columns)

    removed_by_nan = cols_before_nan - cols_after_nan
    for desc in sorted(removed_by_nan):
        removal_report.append({
            'Descriptor': desc,
            'Reason_for_Removal': 'Invalid or All-Null'
        })

    kept_indices = df_clean.dropna().index
    df_clean = df_clean.loc[kept_indices]

    if df_clean.empty:
        raise ValueError("Nenhuma linha restou após a remoção de valores nulos (NaNs).")

    cols_before_variance = set(df_clean.columns)
    selector = VarianceThreshold(threshold=variance_threshold)
    selector.fit(df_clean)

    df_clean = df_clean[df_clean.columns[selector.get_support()]]
    cols_after_variance = set(df_clean.columns)

    removed_by_variance = cols_before_variance - cols_after_variance
    for desc in sorted(removed_by_variance):
        removal_report.append({
            'Descriptor': desc,
            'Reason_for_Removal': 'Low Variance'
        })

    if remove_high_corr and not df_clean.empty and df_clean.shape[1] > 1:
        corr_matrix = df_clean.corr(method='kendall').abs()
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

        removed_by_corr = [column for column in upper.columns if any(upper[column] > corr_threshold)]
        df_clean = df_clean.drop(columns=removed_by_corr)

        for desc in sorted(removed_by_corr):
            removal_report.append({
                'Descriptor': desc,
                'Reason_for_Removal': 'High Correlation'
            })

    df_clean.reset_index(drop=True, inplace=True)

    for col_name, col_data in reversed(id_cols.items()):
        aligned_col = col_data.loc[kept_indices].reset_index(drop=True)
        df_clean.insert(0, col_name, aligned_col)

    df_report = pd.DataFrame(removal_report)

    return df_clean, df_report


# =============================================================================
# 3. DESEJABILIDADE / AVRAM
# =============================================================================

def avram_function(x, o, a, b, c):
    """
    Função de desejabilidade no formato indicado no texto.
    """
    z = -(x - b) / c
    return o + a * np.exp(-np.exp(z) - z + 1)


def fit_desirability_from_reference_and_apply(reference_vals, target_vals, desc_name="descriptor"):
    """
    Ajusta a função de desejabilidade usando apenas os valores de referência
    (repelentes) e aplica aos valores do conjunto inteiro.
    """
    reference_vals = np.asarray(reference_vals, dtype=float)
    target_vals = np.asarray(target_vals, dtype=float)

    ref_mask = np.isfinite(reference_vals)
    tgt_mask = np.isfinite(target_vals)

    ref_clean = reference_vals[ref_mask]

    if len(ref_clean) < 2:
        return np.full_like(target_vals, 0.5, dtype=float)

    try:
        hist, bin_edges = np.histogram(ref_clean, bins=30, density=True)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

        if len(hist) == 0 or np.all(hist == 0):
            return np.full_like(target_vals, 0.5, dtype=float)

        std_dev = np.std(ref_clean)
        p0 = [
            0.0,
            np.max(hist),
            np.median(ref_clean),
            std_dev if std_dev > 1e-6 else 1.0
        ]

        with warnings.catch_warnings():
            warnings.simplefilter("error", OptimizeWarning)
            warnings.simplefilter("error", RuntimeWarning)

            popt, _ = curve_fit(
                avram_function,
                bin_centers,
                hist,
                p0=p0,
                maxfev=20000
            )

        d_vals = np.full_like(target_vals, np.nan, dtype=float)
        d_vals[tgt_mask] = avram_function(target_vals[tgt_mask], *popt)

        ref_d = avram_function(ref_clean, *popt)
        min_d = np.nanmin(ref_d)
        max_d = np.nanmax(ref_d)

        d_norm = np.full_like(target_vals, np.nan, dtype=float)

        if np.isclose(max_d, min_d):
            d_norm[tgt_mask] = 0.5
        else:
            d_norm[tgt_mask] = (d_vals[tgt_mask] - min_d) / (max_d - min_d)
            d_norm[tgt_mask] = np.clip(d_norm[tgt_mask], 0, 1)

        return np.nan_to_num(d_norm, nan=0.5)

    except Exception:
        d_norm = np.full_like(target_vals, np.nan, dtype=float)

        if len(ref_clean) >= 2 and not np.isclose(np.nanmin(ref_clean), np.nanmax(ref_clean)):
            ref_min = np.nanmin(ref_clean)
            ref_max = np.nanmax(ref_clean)
            d_norm[tgt_mask] = (target_vals[tgt_mask] - ref_min) / (ref_max - ref_min)
            d_norm[tgt_mask] = np.clip(d_norm[tgt_mask], 0, 1)
        else:
            d_norm[tgt_mask] = 0.5

        return np.nan_to_num(d_norm, nan=0.5)


def fit_and_normalize_desirability_safe(x_vals, desc_name):
    """
    Mantida por compatibilidade com código antigo.
    """
    return fit_desirability_from_reference_and_apply(
        reference_vals=x_vals,
        target_vals=x_vals,
        desc_name=desc_name
    )


# =============================================================================
# 4. QER + ROC
# =============================================================================

def calculate_and_plot_qer_roc(
    dataframes: List[pd.DataFrame],
    df_names: List[str],
    activity_col: str = 'Activity',
    positive_label=1,
    roc_png_path: Optional[str] = None
) -> Optional[List[pd.DataFrame]]:
    """
    Mantém a chamada original do seu código:
    - escolhe os 6 descritores mais correlacionados por Kendall com a classe
    - ajusta a desejabilidade só com os repelentes
    - combina por média geométrica
    - plota ROC-AUC
    """
    if not dataframes:
        print("Aviso: Nenhuma lista de DataFrames foi fornecida.")
        return None

    if len(dataframes) != len(df_names):
        raise ValueError("O número de DataFrames deve ser igual ao número de nomes fornecidos.")

    sns.set_theme(style="whitegrid", palette="deep")
    plt.figure(figsize=(12, 10))

    processed_dfs = []
    curves_plotted = 0

    for df, name in zip(dataframes, df_names):
        if activity_col not in df.columns:
            print(f"Aviso: Pulando DataFrame '{name}' pois a coluna '{activity_col}' não foi encontrada.")
            processed_dfs.append(df)
            continue

        df_final = df.copy()

        unique_vals = sorted(pd.Series(df_final[activity_col]).dropna().unique().tolist())
        if len(unique_vals) != 2:
            print(f"Aviso: Pulando '{name}' porque Activity não parece binária. Valores encontrados: {unique_vals}")
            processed_dfs.append(df)
            continue

        if positive_label not in unique_vals:
            print(f"Aviso: Pulando '{name}' porque o rótulo positivo {positive_label} não está presente.")
            processed_dfs.append(df)
            continue

        numeric_cols = df_final.select_dtypes(include=np.number).columns.tolist()
        descriptors_only = [d for d in numeric_cols if d != activity_col]

        if not descriptors_only:
            print(f"Aviso: Pulando DataFrame '{name}' por falta de descritores numéricos.")
            processed_dfs.append(df)
            continue

        correlations = df_final[descriptors_only + [activity_col]].corr(method='kendall')[activity_col].drop(activity_col)
        descriptors_to_use = correlations.abs().nlargest(6).index.tolist()

        if not descriptors_to_use:
            print(f"Aviso: Nenhum descritor correlacionado encontrado para '{name}'.")
            processed_dfs.append(df)
            continue

        print(f"\nProcessando '{name}':")
        print(f"  Descritores selecionados por Kendall: {descriptors_to_use}")

        repel_mask = df_final[activity_col] == positive_label
        df_repellents = df_final.loc[repel_mask, descriptors_to_use].copy()

        if df_repellents.empty:
            print(f"Aviso: Nenhum repelente encontrado em '{name}'.")
            processed_dfs.append(df)
            continue

        desirability_scores = {}

        for desc in descriptors_to_use:
            ref_vals = pd.to_numeric(df_repellents[desc], errors='coerce').values
            target_vals = pd.to_numeric(df_final[desc], errors='coerce').values

            desirability_scores[desc] = fit_desirability_from_reference_and_apply(
                reference_vals=ref_vals,
                target_vals=target_vals,
                desc_name=desc
            )

        desirability_df = pd.DataFrame(desirability_scores, index=df_final.index)

        eps = 1e-12
        qer_scores = np.prod(desirability_df.clip(lower=eps), axis=1) ** (1 / desirability_df.shape[1])

        df_final['QER'] = qer_scores

        y_true = df_final[activity_col].astype(int).values
        y_score = df_final['QER'].astype(float).values

        fpr, tpr, _ = roc_curve(y_true, y_score, pos_label=positive_label)
        roc_auc = auc(fpr, tpr)

        plt.plot(fpr, tpr, lw=2.5, label=f'{name} (AUC = {roc_auc:.2f})')
        print(f"  Resultado para '{name}': AUC = {roc_auc:.2f}")

        processed_dfs.append(df_final)
        curves_plotted += 1

    if curves_plotted == 0:
        print("Nenhuma curva ROC pôde ser gerada.")
        plt.close()
        return processed_dfs

    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', alpha=0.8)
    plt.xlabel('False Positive Rate', fontsize=14)
    plt.ylabel('True Positive Rate (Sensitivity)', fontsize=14)
    plt.title('ROC-AUC', fontsize=16)
    plt.legend(loc="lower right", fontsize=12)
    plt.grid(True)
    plt.tight_layout()

    if roc_png_path:
        plt.savefig(roc_png_path, dpi=300, bbox_inches='tight')

    plt.show()
    plt.close()

    return processed_dfs