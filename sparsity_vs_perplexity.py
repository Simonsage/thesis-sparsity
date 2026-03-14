import matplotlib.pyplot as plt

# Data points
sparsity = [0, 89, 89]               # sparsity in percent
perplexity = [120, 874, 2368]         # corresponding perplexities
labels = ['Dense (0%)', 'Our Method (89%)', 'Magnitude Pruning (89%)']
colors = ['blue', 'green', 'red']
markers = ['o', 's', '^']

plt.figure(figsize=(8, 5))
for i in range(len(sparsity)):
    plt.scatter(sparsity[i], perplexity[i], 
                color=colors[i], marker=markers[i], s=200, 
                label=labels[i], zorder=5)
    plt.text(sparsity[i] + 1, perplexity[i] * 1.1, 
             f'{perplexity[i]}', fontsize=10, fontweight='bold')

# Add a faint line connecting the magnitude pruning points (if you had more data)
# Here we just show the points

plt.xlabel('Sparsity (%)', fontsize=12)
plt.ylabel('Perplexity', fontsize=12)
plt.title('Sparsity vs. Perplexity on Realistic Validation Set', fontsize=14)
plt.yscale('log')  # log scale because perplexities differ widely
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend(fontsize=10, frameon=True)
plt.tight_layout()
plt.savefig('sparsity_vs_perplexity.png', dpi=300)
plt.show()
