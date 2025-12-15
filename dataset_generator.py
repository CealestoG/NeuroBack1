import numpy as np
import pandas as pd

def generate_neuro_dataset(n_samples=10000, random_state=42):
    """
    Generate synthetic UX-interaction dataset inspired by ADHD, Autism, Epilepsy.
    Includes realistic noise and multitasking/distraction confounders.
    """
    np.random.seed(random_state)

    data = {
        # Core UX features 

        "task_switch_rate": np.random.poisson(3, n_samples),     # switches/min
        "click_rate": np.random.randint(5, 50, n_samples),       # clicks/min
        "scroll_depth": np.random.uniform(0.2, 1.0, n_samples),  # 20% - 100%
        "time_on_task": np.random.randint(10, 300, n_samples),   # seconds
        "error_rate": np.random.uniform(0.0, 0.3, n_samples),    # error %
        "keystroke_rate": np.random.randint(0, 120, n_samples),  # keystrokes/min

        # Clinical-inspired features
        "idle_time": np.random.exponential(scale=30, size=n_samples),  # ADHD users idle often
        "response_time_var": np.random.normal(2, 0.5, n_samples),      # higher variability
        "rhythmic_disruption": np.random.uniform(0, 1, n_samples),     # epilepsy seizure proxy
        "scroll_consistency": np.random.normal(0.7, 0.1, n_samples),   # autism repetitive patterns

        # Confounders (distractions, multitasking, stressors)
        "background_tabs": np.random.poisson(5, n_samples),            # # of open tabs
        "notifications": np.random.poisson(2, n_samples),              # notifications/min
        "multitask_level": np.random.randint(0, 3, n_samples),         # 0=none, 2=high
        "fatigue_level": np.random.uniform(0, 1, n_samples),           # 0=fresh, 1=very tired
    }

    df = pd.DataFrame(data)

    # Target: Cognitive Overload (binary for now)
    # Weighted combination of UX + neuro features
    overload_score = (
        0.4*df["task_switch_rate"] +
        0.3*df["error_rate"]*10 +
        0.2*df["idle_time"]/30 +
        0.3*df["response_time_var"] +
        0.5*df["rhythmic_disruption"]*5 +
        0.2*df["multitask_level"] +
        0.2*df["fatigue_level"]*5
    )

    # Normalize into binary label
    threshold = np.percentile(overload_score, 65)  # top 35% labeled overloaded
    df["cognitive_overload"] = (overload_score > threshold).astype(int)

    return df

# Example 
df = generate_neuro_dataset(n_samples=15000)

# Save to CSV
df.to_csv("neuro_dataset.csv", index=False)

print("Dataset saved as neuro_dataset.csv")
print(df.head())
print("Shape:", df.shape)