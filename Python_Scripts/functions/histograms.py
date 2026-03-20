import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import os
from scipy.stats import gaussian_kde

# ==============================================================================
# FUNÇÃO PARA CALCULAR ESTATÍSTICAS
# ==============================================================================
def calculate_and_save_statistics(df, properties, statistics_xlsx_path):
    """Calcula e salva as estatísticas descritivas para as propriedades fornecidas."""
    missing_properties = [prop for prop in properties if prop not in df.columns]
    if missing_properties:
        print(f"Erro no arquivo '{os.path.basename(statistics_xlsx_path)}': As seguintes propriedades estão faltando: {', '.join(missing_properties)}")
        return

    statistics_data = {prop: {} for prop in properties}
    for prop in properties:
        column_data = df[prop].dropna()
        if not column_data.empty:
            stats = {
                'Mean': np.mean(column_data),
                'Median': np.median(column_data),
                'Mode': column_data.mode().iloc[0] if not column_data.mode().empty else np.nan,
                'Standard Deviation': np.std(column_data, ddof=1),
                'Variance': np.var(column_data, ddof=1),
                '70th Percentile': np.percentile(column_data, 70),
                '80th Percentile': np.percentile(column_data, 80),
                '90th Percentile': np.percentile(column_data, 90),
                '95th Percentile': np.percentile(column_data, 95)
            }
            statistics_data[prop] = stats
        else:
            statistics_data[prop] = {stat: np.nan for stat in ['Mean', 'Median', 'Mode', 'Standard Deviation', 'Variance', '70th Percentile', '80th Percentile', '90th Percentile', '95th Percentile']}
    
    statistics_df = pd.DataFrame(statistics_data).T
    statistics_df.to_excel(statistics_xlsx_path)
    print(f'--> Estatísticas para {os.path.basename(statistics_xlsx_path)} salvas.')


# ==============================================================================
# FUNÇÃO PARA PLOTAR HISTOGRAMAS
# ==============================================================================
def plot_comparison_histogram_panel(all_data, properties, output_dir, font_sizes, hist_colors, kde_line_colors, 
                                      kde_linewidth=2.5, ylim_min=0, ylim_max=140):
    """Gera um painel de histogramas sobrepostos com escala Y fixa por padrão."""
    print("\n--- Gerando Painel de Histogramas Sobrepostos (Frequência) ---")
    plt.style.use('seaborn-v0_8-white')
    num_plots = len(properties)
    ncols = 2
    nrows = (num_plots + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(20, 9 * nrows))
    axes_flat = axes.flatten()

    for i, prop in enumerate(properties):
        ax = axes_flat[i]
        all_values_for_prop = np.concatenate([df[prop].dropna() for name, df in all_data.items() if prop in df.columns and not df[prop].dropna().empty])
        
        if all_values_for_prop.size == 0:
            ax.text(0.5, 0.5, 'Dados não disponíveis', ha='center', va='center', transform=ax.transAxes, fontsize=font_sizes['ax_label'])
            ax.set_title(prop, fontsize=font_sizes['subtitle'])
            continue
            
        bins = np.histogram_bin_edges(all_values_for_prop, bins='auto')
        bin_width = bins[1] - bins[0] if len(bins) > 1 else 1

        for j, (name, df) in enumerate(all_data.items()):
            if prop in df.columns and not df[prop].dropna().empty:
                values = df[prop].dropna()
                hist_color = hist_colors[j % len(hist_colors)]
                kde_color = kde_line_colors[j % len(kde_line_colors)]
                sns.histplot(values, ax=ax, color=hist_color, label=name, stat='count', bins=bins, alpha=0.7)
                
                if len(values) > 1:
                    try:
                        kde = gaussian_kde(values)
                        x_data = np.linspace(values.min(), values.max(), 500)
                        y_data_density = kde(x_data)
                        scaling_factor = len(values) * bin_width
                        y_data_scaled = y_data_density * scaling_factor
                        ax.plot(x_data, y_data_scaled, color=kde_color, linewidth=kde_linewidth, linestyle='--')
                    except Exception as e:
                        print(f"Não foi possível gerar KDE para '{prop}' no dataset '{name}': {e}")

        ax.set_title(prop, fontsize=font_sizes['subtitle'])
        ax.set_xlabel(None)
        if i % 2 == 0: 
            ax.set_ylabel('Frequency', fontsize=font_sizes['ax_label'])
        else: 
            ax.set_ylabel('')
        
        ax.tick_params(axis='both', which='major', labelsize=font_sizes['tick_label'])
        ax.legend(title='Dataset', title_fontsize=font_sizes['legend_title'], fontsize=font_sizes['legend_label'])
        ax.grid(axis='y', linestyle='--', alpha=0.7)
        ax.set_ylim(ylim_min, ylim_max)

    for i in range(len(properties), len(axes_flat)): 
        fig.delaxes(axes_flat[i])
        
    fig.suptitle('', fontsize=font_sizes['title'], y=1.02)
    plt.tight_layout(pad=3.0)
    output_path = os.path.join(output_dir, "panel_overlaid_histograms_frequency.svg")
    fig.savefig(output_path, format='svg', dpi=300)
    print(f"--> Painel de histogramas (frequência) salvo em {output_path}")
    plt.show()
    plt.close(fig)


# ==============================================================================
# FUNÇÃO PARA PLOTAR BOXPLOTS
# ==============================================================================
def plot_grouped_boxplots(all_data, properties, output_dir, font_sizes, hist_colors):
    """Gera um painel de boxplots agrupados."""
    print("\n--- Gerando Painel de Boxplots Agrupados ---")
    dataset_names = list(all_data.keys())
    combined_df_list = []
    for name in dataset_names:
        df = all_data[name]
        valid_properties = [p for p in properties if p in df.columns]
        if not valid_properties: continue
        df_melted = df[valid_properties].melt(var_name='Property', value_name='Value')
        df_melted['Dataset'] = name
        combined_df_list.append(df_melted)
    
    if not combined_df_list:
        print("Não há dados disponíveis para plotar os boxplots.")
        return
        
    combined_df = pd.concat(combined_df_list, ignore_index=True)
    combined_df.dropna(subset=['Value'], inplace=True)
    palette = {name: hist_colors[i % len(hist_colors)] for i, name in enumerate(dataset_names)}
    
    num_plots = len(properties)
    ncols = 2
    nrows = (num_plots + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(20, 9 * nrows))
    axes_flat = axes.flatten()

    for i, prop in enumerate(properties):
        ax = axes_flat[i]
        prop_data = combined_df[combined_df['Property'] == prop]
        if prop_data.empty:
            ax.text(0.5, 0.5, 'Dados não disponíveis', ha='center', va='center', transform=ax.transAxes)
        else:
            sns.boxplot(x='Value', y='Dataset', data=prop_data, ax=ax, orient='h', palette=palette, order=dataset_names)
        
        ax.set_title(prop, fontsize=font_sizes['subtitle'])
        ax.set_xlabel('Value', fontsize=font_sizes['ax_label'])
        ax.set_ylabel('Dataset', fontsize=font_sizes['ax_label'])
        ax.tick_params(axis='both', which='major', labelsize=font_sizes['tick_label'])
        ax.grid(axis='x', linestyle='--', alpha=0.7)

    for i in range(len(properties), len(axes_flat)): 
        fig.delaxes(axes_flat[i])
        
    fig.suptitle('', fontsize=font_sizes['title'], y=1.02)
    plt.tight_layout(pad=3.0)
    output_path = os.path.join(output_dir, "panel_grouped_boxplots.svg")
    fig.savefig(output_path, format='svg', dpi=300)
    print(f"--> Painel de boxplots agrupados salvo em {output_path}")
    plt.show()
    plt.close(fig)


# ==============================================================================
# FUNÇÃO PARA COMBINAR ARQUIVOS DE ESTATÍSTICAS
# ==============================================================================
def combine_statistics_files(stats_files, output_path):
    """Combina múltiplos arquivos de estatísticas em uma única planilha Excel formatada."""
    print("\n--- Combinando e Formatando Arquivo de Estatísticas ---")
    try:
        with pd.ExcelWriter(output_path, engine='xlsxwriter') as writer:
            start_row = 0
            sorted_dataset_names = sorted(stats_files.keys())
            for dataset_name in sorted_dataset_names:
                file_path = stats_files[dataset_name]
                try:
                    df = pd.read_excel(file_path, index_col=0)
                    df.sort_index(inplace=True)
                    pd.DataFrame([dataset_name]).to_excel(writer, sheet_name='Combined_Sorted_Stats', startrow=start_row, header=False, index=False)
                    start_row += 1
                    df.reset_index(inplace=True)
                    df.rename(columns={'index': 'Molecular properties'}, inplace=True)
                    df.to_excel(writer, sheet_name='Combined_Sorted_Stats', startrow=start_row, index=False)
                    start_row += len(df.index) + 1 + 2
                except FileNotFoundError: print(f"AVISO: Não foi possível encontrar o arquivo de estatísticas para combinar: {file_path}")
                except Exception as e: print(f"ERRO ao processar {file_path}: {e}")
        print(f"--> Estatísticas combinadas e formatadas salvas em {output_path}")
    except Exception as e:
        print(f"ERRO: Não foi possível escrever o arquivo Excel combinado. Motivo: {e}")


# ==============================================================================
# FUNÇÃO PRINCIPAL PARA ORQUESTRAR A ANÁLISE
# ==============================================================================
def analyze_and_plot_descriptors(combined_df, output_folder='../../Output_Results'):
    """
    Orquestra a análise completa de um DataFrame com repelentes e inseticidas.
    """
    # --- CONFIGURAÇÕES ---
    HIST_COLORS = ['#4e79a7', '#f28e2b']
    KDE_LINE_COLORS = ['#DC2626', '#000000']
    font_sizes = {
        'title': 30, 'subtitle': 30, 'ax_label': 30, 'tick_label': 30,
        'legend_title': 22, 'legend_label': 20
    }
    figures_folder = os.path.join(output_folder, 'figures')
    tables_folder = os.path.join(output_folder, 'tables')
    os.makedirs(figures_folder, exist_ok=True)
    os.makedirs(tables_folder, exist_ok=True)
    
    # --- ETAPA 1: SEPARAR O DATAFRAME EM GRUPOS ---
    print("--- Separando DataFrame com base na coluna 'Activity' ---")
    repellents_df = combined_df[combined_df['Activity'] == 1].copy()
    insecticides_df = combined_df[combined_df['Activity'] == 0].copy()
    
    all_data = {
        'Repellents': repellents_df,
        'Insecticides': insecticides_df
    }
    print(f"Encontrados {len(repellents_df)} repelentes e {len(insecticides_df)} inseticidas.")
    
    # --- ETAPA 2: DETECTAR TODOS OS DESCRITORES PARA ESTATÍSTICAS ---
    ignore_columns = ['SMILES', 'Activity', 'NAME', 'MoleculeImage', 'ROMol', 'ImagePath']
    
    properties_to_analyze = [
        col for col in combined_df.select_dtypes(include=np.number).columns
        if col not in ignore_columns
    ]
    print(f"\nEncontrados {len(properties_to_analyze)} descritores para as estatísticas: {properties_to_analyze}")
    
    # --- ETAPA 3: CALCULAR E SALVAR ESTATÍSTICAS (PARA TODOS OS DESCRITORES) ---
    stats_files_paths = {}
    print("\n--- Calculando e Salvando Estatísticas ---")
    for name, df_group in all_data.items():
        if not df_group.empty:
            stats_output_path = os.path.join(tables_folder, f"{name.replace(' ', '_')}_statistics.xlsx")
            stats_files_paths[name] = stats_output_path
            calculate_and_save_statistics(df_group, properties_to_analyze, stats_output_path)
            
    # --- ETAPA 4: COMBINAR ARQUIVOS DE ESTATÍSTICAS ---
    if len(stats_files_paths) > 1:
        combined_stats_path = os.path.join(tables_folder, "Combined_statistics.xlsx")
        combine_statistics_files(stats_files_paths, combined_stats_path)
        
    # --- ETAPA 5: GERAR GRÁFICOS (APENAS PARA OS 6 DESCRITORES DA LITERATURA) ---
    LITERATURE_PROPERTIES = ['tPSA',  'LogP','EA','Balaban','MW','Fsp3']
    print(f"\nSelecionando os 6 descritores da literatura para os gráficos: {LITERATURE_PROPERTIES}")
    
    if len(all_data) > 1:
        plot_comparison_histogram_panel(all_data, LITERATURE_PROPERTIES, figures_folder, font_sizes,
                                          hist_colors=HIST_COLORS, kde_line_colors=KDE_LINE_COLORS)
        plot_grouped_boxplots(all_data, LITERATURE_PROPERTIES, figures_folder, font_sizes, 
                                  hist_colors=HIST_COLORS)
    else:
        print("\nNão foram carregados dados suficientes para comparação. São necessários repelentes e inseticidas.")
    
    print("\nProcessamento concluído.")