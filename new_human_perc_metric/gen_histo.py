import matplotlib.pyplot as plt
import numpy as np
import os

# Dati
embedding_dims = [64, 128, 256, 512]
mse = [0.239, 0.296, 0.272, 0.199]
mae = [0.450, 0.521, 0.502, 0.420]
rmse = [0.487, 0.544, 0.524, 0.446]

# Impostazioni
bar_width = 0.2
x = np.arange(len(embedding_dims))

# Stile
plt.style.use('default')
fig, ax = plt.subplots(figsize=(10, 6))
fig.patch.set_facecolor('white')
ax.set_facecolor('white')

# Barre
ax.bar(x - bar_width, mse, width=bar_width, label='MSE')
ax.bar(x, mae, width=bar_width, label='MAE')
ax.bar(x + bar_width, rmse, width=bar_width, label='RMSE')

# Etichette e titolo
ax.set_title('Metrics with different dimension of embedding', fontsize=18)
ax.set_xlabel('Embedding Dimension', fontsize=14)
ax.set_ylabel('Metric Value', fontsize=14)
ax.set_xticks(x)
ax.set_xticklabels([str(dim) for dim in embedding_dims], fontsize=12)
ax.tick_params(axis='y', labelsize=12)
ax.legend(fontsize=12)

# Griglia
#ax.grid(True, axis='y', linestyle='--', alpha=0.7)

# Salvataggio
output_path = 'plot/embedding_metrics_histogram.png'
os.makedirs(os.path.dirname(output_path), exist_ok=True)
plt.tight_layout()
plt.savefig(output_path)
plt.close()
