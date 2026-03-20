import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple

# ====================================================================================
# --- CONFIGURAÇÕES GLOBAIS (sem alterações) ---
# ====================================================================================
TOP_N_CONFIG = {"DC1": 10, "DC2": 20, "DC3": 15, "DC4": 10, "DC5": 5}
DESCRIPTORS_TO_REMOVE_CONFIG = {
    "DC1": ['rdf_mean'],
    "DC2": ['NumUnspecifiedAtomStereoCenters', 'HallKierAlpha'],
    "DC3": ['FpDensityMorgan3'],
    "DC4": [],
    "DC5": []
}
PANELS_CONFIG = [
    (['DC1', 'DC2'], (28, 14), "../../Output_Results/figures/Painel_Correlacao_DC1_e_DC2.svg"),
    (['DC3', 'DC4', 'DC5'], (36, 12), "../../Output_Results/figures/Painel_Correlacao_DC3_DC4_DC5.svg")
]
FONTSIZE_SUBPLOT_TITLE = 30
FONTSIZE_AXIS_LABELS = 24
FONTSIZE_TICK_LABELS = 22
FONTSIZE_NO_DATA_TEXT = 18
FONT_WEIGHT_TITLES = 'bold'


# ====================================================================================
# --- FUNÇÕES AUXILIARES (MODIFICADA) ---
# ====================================================================================
def _calculate_sorted_correlations(df: pd.DataFrame) -> pd.Series:
    """
    Calcula e retorna a lista COMPLETA de correlações de Kendall com a coluna 'Activity', ordenada.
    """
    # --- ALTERAÇÃO APLICADA AQUI ---
    target_column = 'Activity'
    
    if target_column not in df.columns:
        print(f"AVISO: Coluna '{target_column}' não encontrada. Impossível calcular correlações.")
        return None
        
    cols_to_exclude = ['Molecule_Name', target_column]
    descriptor_cols = df.drop(columns=cols_to_exclude, errors='ignore').select_dtypes(include='number')
    
    data_for_corr = pd.concat([descriptor_cols, df[target_column]], axis=1)
    correlations = data_for_corr.corr(method='kendall')[target_column].drop(target_column)
    
    # Lógica para manter apenas o melhor descritor de cada grupo (ex: RDF10, RDF20 -> mantém o de maior corr)
    best_correlations_per_group = {}
    for descriptor, corr_value in correlations.items():
        base_name = descriptor.rsplit('_', 1)[0] if '_' in descriptor else descriptor
        abs_corr = abs(corr_value)
        if base_name not in best_correlations_per_group or abs_corr > best_correlations_per_group[base_name][1]:
            best_correlations_per_group[base_name] = (descriptor, abs_corr)
            
    descriptors_to_keep = [item[0] for item in best_correlations_per_group.values()]
    filtered_correlations = correlations.loc[descriptors_to_keep]
    
    return filtered_correlations.reindex(filtered_correlations.abs().sort_values(ascending=False).index)

def _plot_single_correlation(ax, correlations: pd.Series, title: str, show_ylabel: bool = True):
    """Desenha um único gráfico de barras de correlação."""
    if correlations is None or correlations.empty:
        ax.text(0.5, 0.5, "Sem dados para exibir", ha='center', va='center', fontsize=FONTSIZE_NO_DATA_TEXT)
        ax.set_xticks([]); ax.set_yticks([])
    else:
        sorted_correlations = correlations.sort_values(ascending=False)
        palette = ['#4CAF50' if val > 0 else '#FF9800' for val in sorted_correlations.values]
        sns.barplot(x=sorted_correlations.values, y=sorted_correlations.index, palette=palette, orient='h', ax=ax)
        ax.axvline(x=0, color='gray', linestyle='--'); ax.grid(axis='x', linestyle='--', alpha=0.7)
        ax.set_xlabel("Kendall's Tau (τ)", fontsize=FONTSIZE_AXIS_LABELS)
        ax.tick_params(axis='x', labelsize=FONTSIZE_TICK_LABELS); ax.tick_params(axis='y', labelsize=FONTSIZE_TICK_LABELS)
    ax.set_title(title, fontsize=FONTSIZE_SUBPLOT_TITLE, pad=20, weight=FONT_WEIGHT_TITLES)
    ax.set_ylabel("Descriptor" if show_ylabel else "", fontsize=FONTSIZE_AXIS_LABELS)

def _create_correlation_panels(datasets_correlations, descriptors_to_remove, panel_configurations):
    """Organiza e plota os painéis de gráficos."""
    local_datasets = {k: v.copy() for k, v in datasets_correlations.items() if v is not None}
    print("\n--- Removendo descritores especificados ---")
    for name, desc_list in descriptors_to_remove.items():
        if name in local_datasets and not local_datasets[name].empty:
            removed_count = len(set(desc_list) & set(local_datasets[name].index))
            if removed_count > 0:
                local_datasets[name] = local_datasets[name].drop(desc_list, errors='ignore')
                print(f"Em '{name}', {removed_count} descritor(es) foram removidos.")
    for i, (datasets_in_panel, figsize, filename) in enumerate(panel_configurations):
        print(f"\n--- Gerando Painel {i+1}: {filename} ---")
        fig, axes = plt.subplots(1, len(datasets_in_panel), figsize=figsize, squeeze=False)
        axes = axes.flatten()
        for j, dc_name in enumerate(datasets_in_panel):
            _plot_single_correlation(axes[j], local_datasets.get(dc_name), dc_name, show_ylabel=(j == 0))
        plt.tight_layout(pad=4.0)
        try:
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"Gráfico salvo com sucesso como '{filename}'")
        except Exception as e:
            print(f"Erro ao salvar o gráfico '{filename}': {e}")
    print("\n--- Geração de gráficos finalizada ---")


# ====================================================================================
# --- FUNÇÃO PRINCIPAL (sem alterações) ---
# ====================================================================================
def generate_analysis_panels(df_dc1: pd.DataFrame, df_rdkit: pd.DataFrame):
    """
    Executa o fluxo completo de análise e plotagem de correlações a partir de dois DataFrames.
    """
    datasets_correlations = {}

    print(f"--- Processando DataFrame DC1 ---")
    try:
        if df_dc1 is not None and not df_dc1.empty:
            all_dc1_correlations = _calculate_sorted_correlations(df_dc1)
            if all_dc1_correlations is not None:
                datasets_correlations['DC1'] = all_dc1_correlations.head(TOP_N_CONFIG['DC1'])
                print(f"Análise do DC1 concluída. {len(datasets_correlations.get('DC1', []))} melhores descritores selecionados.")
        else:
            print("AVISO: O DataFrame para DC1 está vazio ou é nulo.")
    except Exception as e:
        print(f"ERRO inesperado ao processar o DataFrame DC1: {e}")

    print(f"\n--- Processando DataFrame RDKit ---")
    try:
        if df_rdkit is not None and not df_rdkit.empty:
            rdkit_full_correlations = _calculate_sorted_correlations(df_rdkit)
            if rdkit_full_correlations is not None:
                print("Análise completa do RDKit concluída. Gerando subconjuntos DC2-DC5...")
                for dc_name, top_n in TOP_N_CONFIG.items():
                    if dc_name != 'DC1':
                        datasets_correlations[dc_name] = rdkit_full_correlations.head(top_n)
                print("Subconjuntos DC2, DC3, DC4 e DC5 criados com sucesso.")
            else:
                print("Não foi possível gerar os datasets RDKit devido a um erro na análise.")
        else:
             print("AVISO: O DataFrame para RDKit está vazio ou é nulo.")
    except Exception as e:
        print(f"ERRO inesperado ao processar o DataFrame RDKit: {e}")

    if not datasets_correlations:
        print("\nNenhum dado de correlação foi gerado. Nenhum gráfico será criado.")
        return

    _create_correlation_panels(
        datasets_correlations=datasets_correlations,
        descriptors_to_remove=DESCRIPTORS_TO_REMOVE_CONFIG,
        panel_configurations=PANELS_CONFIG
    )

    plt.show()
    print("\n--- Script Finalizado ---")