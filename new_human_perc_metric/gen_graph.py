import json
import matplotlib.pyplot as plt
from pathlib import Path

#Percorso del file JSON
metrics_path = Path("saved/models/metric_resnet_True_human_perc/0923_201926/metrics/metrics.json")  # ← aggiorna con il tuo path reale
output_dir = metrics_path.parent / "plots"
output_dir.mkdir(parents=True, exist_ok=True)

# Carica le metriche
with open(metrics_path, 'r') as f:
    metrics = json.load(f)

train_acc = metrics.get("train_accuracy", [])
val_acc = metrics.get("val_accuracy", [])
train_loss = metrics.get("train_loss", [])
val_loss = metrics.get("val_loss", [])
epochs = list(range(1, len(train_acc) + 1))

plt.style.use('ggplot')

# accuracy
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(epochs, train_acc, label='Train Accuracy', marker='o', color='steelblue')
ax.plot(epochs, val_acc, label='Validation Accuracy', marker='s', color='darkorange')
ax.set_title('Accuracy for Epoch', fontsize=14)
ax.set_xlabel('Epoch', fontsize=12)
ax.set_ylabel('Accuracy', fontsize=12)
ax.legend()
ax.grid(True, linestyle='--', alpha=0.6)
ax.set_facecolor('white')  # ← sfondo interno bianco
fig.tight_layout()
fig.savefig(output_dir / "accuracy_plot.png", dpi=300, facecolor='white')  # ← sfondo esterno bianco
plt.show()

#  Loss Plot
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(epochs, train_loss, label='Train Loss', marker='o', color='firebrick')
ax.plot(epochs, val_loss, label='Validation Loss', marker='s', color='forestgreen')
ax.set_title('Loss for Epoch', fontsize=14)
ax.set_xlabel('Epoch', fontsize=12)
ax.set_ylabel('Loss', fontsize=12)
ax.legend()
ax.grid(True, linestyle='--', alpha=0.6)
ax.set_facecolor('white')  # ← sfondo interno bianco
fig.tight_layout()
fig.savefig(output_dir / "loss_plot.png", dpi=300, facecolor='white')  # ← sfondo esterno bianco
plt.show()


#  Istogramma finale comparativo
final_acc = [train_acc[-1], val_acc[-1]]
final_loss = [train_loss[-1], val_loss[-1]]
labels = ['Train', 'Validation']
bar_width = 0.35
x = range(len(labels))

fig, ax = plt.subplots(figsize=(10, 6))
ax.bar(x, final_acc, width=bar_width, label='Accuracy', color='skyblue')
ax.bar([i + bar_width for i in x], final_loss, width=bar_width, label='Loss', color='salmon')
ax.set_xticks([i + bar_width / 2 for i in x])
ax.set_xticklabels(labels, fontsize=12)
ax.set_ylabel("Valore", fontsize=12)
ax.set_title("Confronto Finale: Accuracy vs Loss", fontsize=14)
ax.legend()
ax.grid(axis='y', linestyle='--', alpha=0.5)
ax.set_facecolor('white')  # ← sfondo interno bianco
fig.tight_layout()
fig.savefig(output_dir / "final_comparison.png", dpi=300, facecolor='white')  # ← sfondo esterno bianco
plt.show()

