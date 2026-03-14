import matplotlib.pyplot as plt

# ========================
# Data from final_high_sparsity.log
# ========================
steps = [50, 100, 150, 200, 250, 300, 350, 400, 450, 500,
         550, 600, 650, 700, 750, 800, 850, 900, 950, 1000]

# Losses
total_loss = [11.4128, 10.4637, 10.1726, 10.5359, 9.6390, 9.2234, 9.0237, 8.9952, 8.8769, 8.4424,
              8.5128, 8.3403, 8.2070, 7.9550, 8.0399, 7.8282, 7.6085, 7.5182, 7.3156, 7.2814]
task_loss = [2.4724, 1.6013, 1.3998, 1.8615, 1.0684, 0.7617, 0.6743, 0.7609, 0.7596, 0.4441,
             0.6347, 0.5832, 0.5713, 0.4409, 0.6469, 0.5555, 0.4554, 0.4840, 0.3992, 0.4816]
penalty = [8.9404, 8.8625, 8.7729, 8.6745, 8.5705, 8.4617, 8.3494, 8.2343, 8.1173, 7.9984,
           7.8781, 7.7572, 7.6357, 7.5141, 7.3930, 7.2728, 7.1530, 7.0342, 6.9164, 6.7998]

# Average keep probability → sparsity (%)
keep_prob = [0.4990, 0.4977, 0.4962, 0.4945, 0.4928, 0.4909, 0.4890, 0.4870, 0.4849, 0.4828,
             0.4807, 0.4785, 0.4763, 0.4741, 0.4719, 0.4697, 0.4675, 0.4652, 0.4630, 0.4608]
sparsity = [100 * (1 - p) for p in keep_prob]

# Temperatures for three layers
temp_attn = [1.0016, 0.9878, 0.9588, 0.9158, 0.9081, 0.8621, 0.8242, 0.7812, 0.7392, 0.6892,
             0.6392, 0.5942, 0.5492, 0.4992, 0.4542, 0.4092, 0.3692, 0.3192, 0.2692, 0.2192]
temp_proj = [1.0030, 0.9984, 0.9745, 0.9475, 0.9400, 0.8990, 0.8783, 0.8433, 0.8113, 0.7643,
             0.7143, 0.6793, 0.6343, 0.5843, 0.5393, 0.4974, 0.4574, 0.4074, 0.3574, 0.3074]
temp_mlp = [1.0077, 1.0089, 0.9960, 0.9821, 0.9780, 0.9620, 0.9424, 0.9075, 0.8806, 0.8466,
            0.8036, 0.7686, 0.7236, 0.6776, 0.6327, 0.5907, 0.5507, 0.5007, 0.4507, 0.4007]

# Final comparison (dense, magnitude, our method)
final_sparsity = [0, 89, 89]
final_ppl = [120, 2368, 874]
final_labels = ['Dense (0%)', 'Magnitude Pruning (89%)', 'Our Method (89%)']
final_colors = ['blue', 'red', 'green']

# ========================
# Plot 1: Loss curves
# ========================
plt.figure(figsize=(8,5))
plt.plot(steps, total_loss, 'o-', label='Total Loss')
plt.plot(steps, task_loss, 's-', label='Task Loss')
plt.plot(steps, penalty, '^-', label='Sparsity Penalty')
plt.xlabel('Training Step')
plt.ylabel('Loss')
plt.title('Training Loss Evolution (λ=100, target keep=0.2)')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig('loss_curves.png', dpi=300)
print("Saved loss_curves.png")

# ========================
# Plot 2: Sparsity evolution
# ========================
plt.figure(figsize=(8,5))
plt.plot(steps, sparsity, 'o-', color='green')
plt.xlabel('Training Step')
plt.ylabel('Sparsity (%)')
plt.title('Sparsity Growth During Training')
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig('sparsity_evolution.png', dpi=300)
print("Saved sparsity_evolution.png")

# ========================
# Plot 3: Temperature evolution (layer 0)
# ========================
plt.figure(figsize=(8,5))
plt.plot(steps, temp_attn, 'o-', label='Attention c_attn')
plt.plot(steps, temp_proj, 's-', label='Attention c_proj')
plt.plot(steps, temp_mlp, '^-', label='MLP c_fc')
plt.xlabel('Training Step')
plt.ylabel('Temperature')
plt.title('Adaptive Temperature Evolution (Layer 0)')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig('temperature_evolution.png', dpi=300)
print("Saved temperature_evolution.png")

# ========================
# Plot 4: Final comparison bar chart
# ========================
plt.figure(figsize=(7,5))
bars = plt.bar(final_labels, final_ppl, color=final_colors)
plt.ylabel('Perplexity')
plt.title('Perplexity at 89% Sparsity (Realistic Validation)')
plt.yscale('log')
for bar, ppl in zip(bars, final_ppl):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50, f'{ppl}',
             ha='center', va='bottom', fontweight='bold')
plt.grid(axis='y', linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig('final_comparison_bar.png', dpi=300)
print("Saved final_comparison_bar.png")

# ========================
# Plot 5: Sparsity vs Perplexity scatter (optional)
# ========================
plt.figure(figsize=(8,5))
plt.scatter(final_sparsity, final_ppl, color=final_colors, s=150, zorder=5)
for i, label in enumerate(final_labels):
    plt.text(final_sparsity[i]+1, final_ppl[i]*1.1, label, fontsize=9)
plt.xlabel('Sparsity (%)')
plt.ylabel('Perplexity')
plt.title('Sparsity vs. Perplexity')
plt.yscale('log')
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.savefig('sparsity_vs_perplexity.png', dpi=300)
print("Saved sparsity_vs_perplexity.png")
