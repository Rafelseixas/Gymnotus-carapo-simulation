import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import math as mt
import os
import shutil
import subprocess

# =============================================================================
# 1. GLOBAL PARAMETERS AND CONFIGURATION
# =============================================================================

# --- Input and Output Parameters ---
NOME_ARQUIVO_CSV = 'tuvira_corrigida_final.csv' # (Use your input filename)
NOME_CSV_SAIDA = 'configuracao2B.csv'
NOME_VIDEO_SAIDA = 'configuracao2B.mp4'

# --- Visualization Parameters ---
PASTA_FRAMES_TEMP = 'frames_temp_N'   # Folder name to save images
TAXA_DE_FRAMES_VIDEO = 30             # (fps) How many frames per second the video will have
LIMITE_POTENCIAL_FIXO = 600.0         # Locks the bar chart scale at (+/- 600V)

# --- Physical Parameters ---
d = np.array([37, 37, 31]); dx, dy, dz = d
E1 = 6.95e-12; E2 = 6.2e-13
K = 1 / (4 * mt.pi * E1)
k_reflexao = (E1 - E2) / (E1 + E2)

# --- N-Charge Model Definition ---
q_base = 1e-6 # Elementary model charge (1.0 micro-Coulomb)

# DEFINE THE N REAL CHARGES
# 'nome': Label for the plot.
# 'carga_fator': Multiplier for 'q_base'. (1.0 = +q_base, -1.0 = -q_base)
# 'position': Defines position as a linear combination of CSV points
#               P_final = a*pos_head + b*pos_mid + c*pos_tail
DEFINICAO_CARGAS_REAIS = [
    {
        'nome': '+q',
        'carga_fator': 1.0, 
        'position': {'head': 1.0, 'mid': 0.0, 'tail': 0.0} 
    },
    {
        'nome': '-q',
        'carga_fator': -1.0,
        'position': {'head': 0.0, 'mid': 0.0, 'tail': 1.0} 
    }
]


# =============================================================================
# 2. PHYSICS SIMULATION FUNCTIONS
# =============================================================================
def gerar_cargas_imagem(posicao_carga, dimensoes, carga_real, carga_imagem):
    """
    Generates positions and values of image charges up to THIRD ORDER (27 charges).
    Alternating signs: Order 0 (+), Order 1 (-), Order 2 (+), Order 3 (-).
    """
    px, py, pz = posicao_carga
    dx, dy, dz = dimensoes
    
    posicoes = [posicao_carga]
    cargas = [carga_real]

    # Order 1 (Faces, 6 charges)
    m = [
        [-px,  py,  pz], [2*dx - px,  py,  pz], # Faces in x
        [ px, -py,  pz], [ px, 2*dy - py,  pz], # Faces in y
        [ px,  py, -pz], [ px,  py, 2*dz - pz]  # Faces in z
    ]
    posicoes.extend(m)
    cargas.extend([-carga_imagem] * 6)

    # Order 2 (Edges, 12 charges)
    e = [
        [-px, -py, pz], [-px, 2*dy-py, pz], [2*dx-px, -py, pz], [2*dx-px, 2*dy-py, pz], # reflections faces xy
        [-px, py, -pz], [-px, py, 2*dz-pz], [2*dx-px, py, -pz], [2*dx-px, py, 2*dz-pz], # reflections faces xz
        [px, -py, -pz], [px, -py, 2*dz-pz], [px, 2*dy-py, -pz], [px, 2*dy-py, 2*dz-pz]  # reflections faces yz
    ]
    posicoes.extend(e)
    cargas.extend([carga_imagem] * 12)

    # Order 3 (Corners, 8 charges)
    c = [
        [-px, -py, -pz], [-px, -py, 2*dz - pz], 
        [-px, 2*dy - py, -pz], [-px, 2*dy - py, 2*dz - pz],
        [2*dx - px, -py, -pz], [2*dx - px, -py, 2*dz - pz], 
        [2*dx - px, 2*dy - py, -pz], [2*dx - px, 2*dy - py, 2*dz - pz]
    ]
    posicoes.extend(c)
    cargas.extend([-carga_imagem] * 8)
    
    return np.array(posicoes), np.array(cargas)

def calcular_potencial_total_em_ponto(ponto_obs, todas_posicoes, todas_cargas, K):
    """Calculates the total scalar electric potential at a point."""
    vetores_r = ponto_obs - todas_posicoes
    distancias = np.linalg.norm(vetores_r, axis=1)
    distancias[distancias == 0] = 1e-9
    potenciais_individuais = K * todas_cargas / distancias
    return np.sum(potenciais_individuais)


# =============================================================================
# 3. DATA PROCESSING FUNCTION
# =============================================================================
def processar_cargas_reais(df, q_base, k_reflexao, definicao_cargas_lista):
    """
    Processes the DataFrame to extract positions of N real charges, 
    based on the definition list.
    """
    dados_processados = []
    
    # Loop over each line (frame) of the CSV file
    for indice, linha in df.iterrows():
        # Extract the 3 base points from CSV for this frame
        pos_head = np.array([linha['head_x'], linha['head_y'], linha['head_z']])
        pos_mid = np.array([linha['mid_x'], linha['mid_y'], linha['mid_z']])
        pos_tail = np.array([linha['tail_x'], linha['tail_y'], linha['tail_z']])
        
        pontos_base = {'head': pos_head, 'mid': pos_mid, 'tail': pos_tail}
        
        cargas_calculadas_neste_frame = []
        
        # Loop over the N-charge
        for definicao_carga in definicao_cargas_lista:
            nome = definicao_carga['nome']
            carga_fator = definicao_carga['carga_fator']
            position = definicao_carga['position']
            
            # 1. Calculate Final Charge Position
            pos_final = np.array([0.0, 0.0, 0.0])
            # Accumulates position based on recipe weights
            if position.get('head', 0.0) != 0.0:
                pos_final += position['head'] * pontos_base['head']
            if position.get('mid', 0.0) != 0.0:
                pos_final += position['mid'] * pontos_base['mid']
            if position.get('tail', 0.0) != 0.0:
                pos_final += position['tail'] * pontos_base['tail']
            
            # 2. Calculate Charge Values
            carga_q = q_base * carga_fator     # Real charge
            carga_qi = carga_q * k_reflexao  # Base image charge
            
            # 3. Store
            cargas_calculadas_neste_frame.append({
                'nome': nome,
                'pos': pos_final,
                'carga': carga_q,
                'carga_imagem': carga_qi
            })
        
        # Stores data for this frame
        dados_processados.append({
            'frame': int(linha['fnum']),
            'cargas_calculadas': cargas_calculadas_neste_frame
        })
        
    return dados_processados


# =============================================================================
# 4. MAIN EXECUTION (DATA PRE-CALCULATION)
# =============================================================================
if __name__ == "__main__":
    # --- STEP 1: Reading, Conversion, and Preparation ---
    try:
        dataframe_coordenadas = pd.read_csv(NOME_ARQUIVO_CSV)
    except FileNotFoundError:
        print(f"ERROR: File '{NOME_ARQUIVO_CSV}' not found. Check the name and location.")
        exit()

    if dataframe_coordenadas.empty:
        print(f"ERROR: The CSV file '{NOME_ARQUIVO_CSV}' is empty or contains only a header.")
        exit()
        
    print("Checking and replacing negative entries with 0...")
    colunas_de_coordenadas = [
        'head_x', 'head_y', 'head_z', 'mid_x', 'mid_y', 'mid_z',
        'tail_x', 'tail_y', 'tail_z'
    ]
    dataframe_coordenadas[colunas_de_coordenadas] = dataframe_coordenadas[colunas_de_coordenadas].clip(lower=0)
    print("Negative values zeroed.")

    print("Converting CSV coordinates from mm to cm...")
    dataframe_coordenadas[colunas_de_coordenadas] = dataframe_coordenadas[colunas_de_coordenadas] / 10.0
    print("Conversion completed.")

    # Calls the processing function
    dados_dos_frames = processar_cargas_reais(
        dataframe_coordenadas, q_base, k_reflexao, DEFINICAO_CARGAS_REAIS
    )
    
    vertices = np.array([[0,0,0],[dx,0,0],[0,dy,0],[0,0,dz],[dx,dy,0],[dx,0,dz],[0,dy,dz],[dx,dy,dz]])
    
    resultados_por_vertice = {i: [] for i in range(len(vertices))}
    lista_frames = []

    # --- STEP 2: Pre-calculation of all frames ---
    print("Iniciando pré-cálculo de todos os frames...")
    
    # Loop over each frame
    for frame_data in dados_dos_frames:
        fnum = frame_data['frame']
        lista_frames.append(fnum)
        
        lista_de_cargas_neste_frame = frame_data['cargas_calculadas']
        
        # Lists to accumulate ALL charges (real + images) for this frame
        todas_as_posicoes_neste_frame = []
        todas_as_cargas_neste_frame = []
        
        # Loop over the N real charges defined for this frame
        for carga_info in lista_de_cargas_neste_frame:
            # Generates the 27 charges (1 real + 26 images) for THIS charge
            pos_imgs, cargas_imgs = gerar_cargas_imagem(
                carga_info['pos'], d, carga_info['carga'], carga_info['carga_imagem']
            )
            todas_as_posicoes_neste_frame.append(pos_imgs)
            todas_as_cargas_neste_frame.append(cargas_imgs)

        # Combines all charges from all N charges
        todas_as_posicoes = np.vstack(todas_as_posicoes_neste_frame)
        todas_as_cargas = np.concatenate(todas_as_cargas_neste_frame)
        
        # Calculates potential at vertices
        for i, vertice in enumerate(vertices):
            potencial = calcular_potencial_total_em_ponto(vertice, todas_as_posicoes, todas_as_cargas, K)
            resultados_por_vertice[i].append(potencial)
            
    print(f"Pre-calculation of {len(dados_dos_frames)} frames completed!")

    # --- STEP 3: Saving results to CSV ---
    print(f"Saving potential results to '{NOME_CSV_SAIDA}'...")
    nomes_colunas = {i: f'V{i+1}' for i in range(len(vertices))}
    df_resultados = pd.DataFrame(resultados_por_vertice).rename(columns=nomes_colunas)
    df_resultados.insert(0, 'frame', lista_frames)
    df_resultados.to_csv(NOME_CSV_SAIDA, index=False)
    print(f"File '{NOME_CSV_SAIDA}' saved successfully!")

    # =============================================================================
    # 5. ANIMATION CREATION (No RAM limit - download FFmpeg)
    # =============================================================================
    
    # --- Figure Preparation ---
    fig = plt.figure(figsize=(16, 8))
    ax1 = fig.add_subplot(1, 2, 1, projection='3d')
    ax2 = fig.add_subplot(1, 2, 2)
    fig.suptitle("Electric Potential Simulation per Frame", fontsize=16)

    # Defines bar chart limits
    potencial_min = -LIMITE_POTENCIAL_FIXO
    potencial_max = LIMITE_POTENCIAL_FIXO

    # Creates temporary folder for frames
    if not os.path.exists(PASTA_FRAMES_TEMP):
        os.makedirs(PASTA_FRAMES_TEMP)
    print(f"\nTemporary folder '{PASTA_FRAMES_TEMP}' created.")

    # --- STEP 5a: Rendering Individual Frames ---
    print(f"Starting rendering of {len(dados_dos_frames)} frames as .png images...")
    total_frames = len(dados_dos_frames)
    
    # Loop to save each frame as an image
    for frame_index in range(total_frames):
        ax1.cla(); ax2.cla()
        
        # Gets data for this frame
        frame_data = dados_dos_frames[frame_index]
        fnum = frame_data['frame']
        lista_de_cargas_neste_frame = frame_data['cargas_calculadas']
        
        # 1. Plotting the N REAL charges
        for i, carga_info in enumerate(lista_de_cargas_neste_frame):
            pos = carga_info['pos']
            cor = 'red' if carga_info['carga'] > 0 else 'cyan'
            # Adds label only on the first frame to avoid duplicates in legend
            label = carga_info['nome'] if frame_index == 0 else None
            ax1.scatter(pos[0], pos[1], pos[2], color=cor, s=100, label=label, depthshade=False)
        
        # 2. Plotting and labeling VERTICES
        label_vertices = 'Vertices' if frame_index == 0 else None
        ax1.scatter(vertices[:,0], vertices[:,1], vertices[:,2], color='purple', marker='X', s=50, label=label_vertices)
        for i, v in enumerate(vertices):
            ax1.text(v[0], v[1], v[2], f' V{i+1}', color='purple')

        # Drawing the box (tank contour lines)
        ax1.plot([0,dx,dx,0,0], [0,0,dy,dy,0], [0,0,0,0,0], 'k-', alpha=0.3)
        ax1.plot([0,dx,dx,0,0], [0,0,dy,dy,0], [dz,dz,dz,dz,dz], 'k-', alpha=0.3)
        ax1.plot([0,0], [0,0], [0,dz], 'k-', alpha=0.3); ax1.plot([dx,dx], [0,0], [0,dz], 'k-', alpha=0.3)
        ax1.plot([dx,dx], [dy,dy], [0,dz], 'k-', alpha=0.3); ax1.plot([0,0], [dy,dy], [0,dz], 'k-', alpha=0.3)
        
        # 3D plot settings
        ax1.set_title(f"Charge Position (Frame: {fnum})")
        ax1.set_xlim(0, dx); ax1.set_ylim(0, dy); ax1.set_zlim(0, dz)
        ax1.set_xlabel('X (cm)'); ax1.set_ylabel('Y (cm)'); ax1.set_zlabel('Z (cm)')
        ax1.legend(loc='upper left'); ax1.grid(True)

        # --- Draws the Bar Chart (ax2) ---
        potenciais_frame_atual = [resultados_por_vertice[i][frame_index] for i in range(len(vertices))]
        cores = ['red' if p > 0 else 'blue' for p in potenciais_frame_atual]
        nomes_vertices = [f'V{i+1}' for i in range(len(vertices))]
        bar_container = ax2.bar(nomes_vertices, potenciais_frame_atual, color=cores)
        
        for rect in bar_container:
            height = rect.get_height()
            ax2.text(rect.get_x() + rect.get_width() / 2., height,
                     f'{height:.1f}', ha='center', va='bottom' if height > 0 else 'top',
                     fontsize=8, color='black')
                     
        ax2.set_title(f"Potential at Vertices (Frame: {fnum})")
        ax2.set_ylabel('Electric Potential (V)')
        
        # Uses the new fixed limits
        ax2.set_ylim(potencial_min, potencial_max)
        
        ax2.grid(axis='y', linestyle='--', alpha=0.7)
        ax2.axhline(0, color='black', linewidth=0.8)
        
        # Saves current figure as a .png file
        nome_arquivo_frame = os.path.join(PASTA_FRAMES_TEMP, f'frame_{frame_index:04d}.png')
        fig.savefig(nome_arquivo_frame, dpi=100) 
        
        # Prints progress to terminal
        print(f"  Progress: {frame_index + 1} / {total_frames} frames saved", end='\r')

    print(f"\nRendering of {total_frames} frames completed.")
    plt.close(fig)

    # --- STEP 5b: Compiling Video with FFmpeg ---
    print(f"\nCompiling the video '{NOME_VIDEO_SAIDA}' using FFmpeg...")
    
    caminho_input = os.path.join(PASTA_FRAMES_TEMP, 'frame_%04d.png')
    
    comando_ffmpeg = [
        'ffmpeg',
        '-r', str(TAXA_DE_FRAMES_VIDEO), # Frame rate (input)
        '-i', caminho_input,             # Input files
        '-c:v', 'libx264',               # Video codec
        '-pix_fmt', 'yuv420p',           # Pixel format
        '-y',                            # Overwrite
        NOME_VIDEO_SAIDA
    ]
    
    try:
        subprocess.run(comando_ffmpeg, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        print(f"Video '{NOME_VIDEO_SAIDA}' saved successfully!")
    except FileNotFoundError:
        print("\nERROR: FFmpeg not found.")
        print("Please install FFmpeg with: sudo apt-get install ffmpeg")
        exit()
    except subprocess.CalledProcessError as e:
        print("\nERROR during FFmpeg execution:")
        print(e.stderr.decode())
        exit()

    # --- STEP 5c: Cleaning Frames ---
    print(f"Cleaning the temporary frames folder '{PASTA_FRAMES_TEMP}'...")
    try:
        shutil.rmtree(PASTA_FRAMES_TEMP)
        print("Cleanup completed.")
    except OSError as e:
        print(f"Error deleting the folder '{PASTA_FRAMES_TEMP}': {e.strerror}")

    print("\nProcess complete!")