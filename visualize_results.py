
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

# Load model comparison results
results = pd.read_csv("model_comparison.csv")

# Display results
print("\nModel Comparison:")
print(results)

# Plot Hit Rate @ 5
plt.figure(figsize=(9, 5))
plt.bar(results["Model"], results["Hit Rate @ 5"])
plt.title("Model Comparison - Hit Rate @ 5")
plt.ylabel("Hit Rate (%)")
plt.xlabel("Recommendation Model")
plt.xticks(rotation=15, ha="right")
plt.tight_layout()
plt.savefig("hit_rate_at_5.png", dpi=300)
plt.close()

# Plot Hit Rate @ 10
plt.figure(figsize=(9, 5))
plt.bar(results["Model"], results["Hit Rate @ 10"])
plt.title("Model Comparison - Hit Rate @ 10")
plt.ylabel("Hit Rate (%)")
plt.xlabel("Recommendation Model")
plt.xticks(rotation=15, ha="right")
plt.tight_layout()
plt.savefig("hit_rate_at_10.png", dpi=300)
plt.close()

print("\nCharts saved successfully!")
