import pandas as pd
import numpy as np
from sklearn.feature_selection import VarianceThreshold
from typing import Union, Tuple

def clean_descriptors(data: Union[str, pd.DataFrame]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Carrega e limpa um DataFrame de descritores moleculares.

    A função remove descritores inválidos, com baixa variância e alta correlação,
    retornando os dados limpos e um relatório das remoções.

    O processo de limpeza inclui:
    1. Remoção de descritores não numéricos ou completamente nulos.
    2. Remoção de amostras (linhas) com qualquer valor nulo.
    3. Remoção de descritores com baixa variância (threshold=0.01).
    4. Remoção de descritores com alta correlação de Kendall (threshold > 0.8).

    Args:
        data (Union[str, pd.DataFrame]): O caminho para o arquivo CSV de entrada
                                         ou um DataFrame pandas já carregado.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]: Uma tupla contendo:
            - df_cleaned (pd.DataFrame): O DataFrame com os descritores limpos.
            - df_report (pd.DataFrame): Um DataFrame de relatório detalhando os
                                        descritores removidos e os motivos.
    
    Raises:
        FileNotFoundError: Se um caminho de arquivo for fornecido e não for encontrado.
        ValueError: Se todas as linhas forem removidas após a limpeza de NaNs.
    """
    # --- 1. Carregar e preparar os dados ---
    if isinstance(data, str):
        df = pd.read_csv(data)
    elif isinstance(data, pd.DataFrame):
        df = data.copy()  # Copia para evitar modificar o DataFrame original
    else:
        raise TypeError("A entrada 'data' deve ser um caminho de arquivo (str) ou um DataFrame pandas.")
        
    df_clean = df.copy()
    removal_report = []

    # Separa colunas de identificação que não devem ser processadas
    id_cols = {}
    for col_name in ["smiles", "Molecule_Name", "Label", "Activity"]:
        if col_name in df_clean.columns:
            id_cols[col_name] = df_clean.pop(col_name)
    
    # --- 2. Limpar Dados Inválidos e Nulos ---
    # Converte tudo para numérico, tratando erros
    for col in df_clean.columns:
        df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')

    # Remove colunas que são inteiramente nulas ou de tipo objeto (após coerção)
    cols_before_nan = set(df_clean.columns)
    df_clean = df_clean.dropna(axis=1, how='all')
    df_clean = df_clean.select_dtypes(include=np.number)
    cols_after_nan = set(df_clean.columns)
    
    removed_by_nan = cols_before_nan - cols_after_nan
    for desc in sorted(list(removed_by_nan)):
        removal_report.append({'Descriptor': desc, 'Reason_for_Removal': 'Invalid or All-Null'})

    # Remove linhas com qualquer valor nulo
    kept_indices = df_clean.dropna().index
    df_clean = df_clean.loc[kept_indices]
    
    if df_clean.empty:
        raise ValueError("Nenhuma linha restou após a remoção de valores nulos (NaNs).")

    # --- 3. Seleção de Features: Baixa Variância ---
    cols_before_variance = set(df_clean.columns)
    selector = VarianceThreshold(threshold=0.01)
    selector.fit(df_clean)
    
    df_clean = df_clean[df_clean.columns[selector.get_support()]]
    cols_after_variance = set(df_clean.columns)
    
    removed_by_variance = cols_before_variance - cols_after_variance
    for desc in sorted(list(removed_by_variance)):
        removal_report.append({'Descriptor': desc, 'Reason_for_Removal': 'Low Variance'})

    # --- 4. Seleção de Features: Alta Correlação ---
    corr_matrix = df_clean.corr(method='kendall').abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    
    removed_by_corr = [column for column in upper.columns if any(upper[column] > 0.8)]
    df_clean = df_clean.drop(columns=removed_by_corr)

    for desc in sorted(removed_by_corr):
        removal_report.append({'Descriptor': desc, 'Reason_for_Removal': 'High Correlation'})
    
    # --- 5. Finalizar e Re-inserir Colunas ---
    df_clean.reset_index(drop=True, inplace=True)
    
    # Re-insere as colunas de identificação alinhadas com os índices mantidos
    for col_name, col_data in reversed(id_cols.items()):
        aligned_col = col_data.loc[kept_indices].reset_index(drop=True)
        df_clean.insert(0, col_name, aligned_col)
    
    # Cria o DataFrame de relatório
    df_report = pd.DataFrame(removal_report)
    
    return df_clean, df_report