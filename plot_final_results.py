import matplotlib.pyplot as plt

methods = ['Dense (0%)', 'Magnitude Pruning (89%)', 'Our Method (89%)']
perplexities = [120, 2368, 874]

plt.figure(figsize=(8,5))
bars = plt.bar(methods, perplexities, color=['blue', 'red', 'green'])
plt.ylabel('Perplexity (lower is better)')
plt.title('Perplexity at 89% Sparsity (Realistic Validation)')
plt.yscale('log')
plt.grid(axis='y', linestyle='--', alpha=0.7)

# Add value labels on bars
for bar, ppl in zip(bars, perplexities):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 50, f'{ppl}', 
             ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig('final_comparison.png', dpi=150)
print("✅ Plot saved as final_comparison.png")
