import matplotlib.pyplot as plt
from env import CampusEnv

env = CampusEnv()
obs, _ = env.reset(seed=42)

infection_over_time = [int(env.infected.sum())]
print(f"Step 0: infected = {infection_over_time[0]}")

MAX_STEPS = 50
for step in range(1, MAX_STEPS + 1):
    obs, reward, terminated, truncated, info = env.step(action=0)
    infection_over_time.append(info["infected_count"])
    print(f"Step {step}: infected = {info['infected_count']}, reward = {reward}")
    if terminated:
        print("Everyone got infected.")
        break

#PLOT 
plt.figure(figsize=(8,5))
plt.plot(infection_over_time, marker='o')
plt.xlabel("Time Step")
plt.ylabel("Number of Infected Agents")
plt.title("Infection Spread Over Time")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("infection_curve .png", dpi=120)
plt.show()

print("\nSaved plot to infection_curve.png") 