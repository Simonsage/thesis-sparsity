import matplotlib.pyplot as plt

# Data from final_high_sparsity.log
steps = [50, 100, 150, 200, 250, 300, 350, 400, 450, 500,
         550, 600, 650, 700, 750, 800, 850, 900, 950, 1000]
keep_prob = [0.4990, 0.4977, 0.4962, 0.4945, 0.4928, 0.4909, 0.4890, 0.4870, 0.4849, 0.4828,
             0.4807, 0.4785, 0.4763, 0.4741, 0.4719, 0.4697, 0.4675, 0.4652, 0.4630, 0.4608]

# Convert keep probability to "soft sparsity" (1 - keep_prob) * 100
soft_sparsity = [100 * (1 - p) for p in keep_prob]

# Final binary sparsity (from log)
final_binary_sparsity = 89.36

plt.figure(figsize=(8,5))
plt.plot(steps, soft_sparsity, 'o-', color='blue', label='Soft sparsity (from keep probability)')
plt.scatter([1000], [final_binary_sparsity], color='red', s=150, zorder=5, label='Final binary sparsity')
plt.xlabel('Training Step')
plt.ylabel('Sparsity (%)')
plt.title('Sparsity Evolution During Training')
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()
plt.tight_layout()
plt.savefig('sparsity_evolution.png', dpi=300)
print("Saved sparsity_evolution.png")
