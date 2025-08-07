import json                   # Para ler/escrever arquivos JSON
import numpy as np           # Para manipulação numérica dos dados
from sklearn.cluster import KMeans  # Para identificar padrões com aprendizado não supervisionado
import matplotlib.pyplot as plt     # (Opcional) Para visualização dos dados

# === 1. Carregar dados do jogador ===
with open('player_data.json', 'r') as file:
    player_data = json.load(file)

# Extrair posições (x, y) do jogador
positions = np.array([[entry['x'], entry['y']] for entry in player_data])

# Verifica se há dados suficientes para análise
if len(positions) < 2:
    print("Poucos dados para análise. Adicione mais posições do jogador.")
    exit()

# === 2. Clusterização simples dos movimentos ===
n_clusters = min(3, len(positions))  # usa até 3 clusters ou menos se houver poucos pontos
kmeans = KMeans(n_clusters=n_clusters, random_state=0)
kmeans.fit(positions)

# Identificar o último ponto do jogador
last_position = positions[-1]

# Calcular o centroide mais próximo (padrão provável de movimento)
closest_centroid_idx = np.argmin(np.linalg.norm(kmeans.cluster_centers_ - last_position, axis=1))
predicted_move = kmeans.cluster_centers_[closest_centroid_idx]

# Arredondar para facilitar uso na Unity
predicted_move = {
    'x': round(float(predicted_move[0]), 2),
    'y': round(float(predicted_move[1]), 2)
}

# === 3. Salvar previsão para Unity usar ===
with open('ai_prediction.json', 'w') as file:
    json.dump({'next_move': predicted_move}, file, indent=2)

print("Previsão salva em 'ai_prediction.json':", predicted_move)

# === 4. (Opcional) Visualizar os clusters ===
plt.scatter(positions[:, 0], positions[:, 1], c=kmeans.labels_, cmap='viridis', label='Movimentos')
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], s=200, c='red', marker='X', label='Centroides')
plt.scatter(predicted_move['x'], predicted_move['y'], c='blue', marker='*', s=150, label='Previsão')
plt.legend()
plt.title('Análise dos Movimentos do Jogador')
plt.xlabel('X')
plt.ylabel('Y')
plt.grid(True)
plt.show()