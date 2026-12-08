import random
import statistics

# import table and mass function from mass.py
try:
    from modules.mass import MONOISOTOPIC_MASS_TABLE, calculate_protein_mass
except ModuleNotFoundError:
    # fallback in case we run this file directly inside the modules folder
    from mass import MONOISOTOPIC_MASS_TABLE, calculate_protein_mass


def calculate_theoretical_stats(seq_length: int = 100) -> dict:
    """Calculates theoretical mean and variance for a random sequence"""
    # grab all 20 amino acid masses as a list
    masses = list(MONOISOTOPIC_MASS_TABLE.values())
    n_aa = len(masses)

    # theoretical mean for one random amino acid
    e_x = sum(masses) / n_aa

    # theoretical variance using the formula from the task
    var_x = sum((m - e_x) ** 2 for m in masses) / n_aa

    # scale up to a sequence of length n
    e_m = seq_length * e_x
    var_m = seq_length * var_x

    return {
        "e_x": e_x,
        "var_x": var_x,
        "e_m": e_m,
        "var_m": var_m,
    }


def run_simulation(seq_length: int = 100, num_trials: int = 10000, seed: int = 69) -> dict:
    """Generates random sequences and finds sample mean and variance"""
    # fix the random seed so we get the same numbers every run
    random.seed(seed)

    # list of all 20 single-letter codes
    amino_acids = list(MONOISOTOPIC_MASS_TABLE.keys())
    simulated_masses = []

    for _ in range(num_trials):
        # pick n random amino acids with equal probability and join into a string
        random_seq = "".join(random.choices(amino_acids, k=seq_length))
        mass = calculate_protein_mass(random_seq)
        simulated_masses.append(mass)

    # calculate sample mean and sample variance
    sample_mean = statistics.mean(simulated_masses)
    sample_var = statistics.variance(simulated_masses)

    return {
        "num_trials": num_trials,
        "seq_length": seq_length,
        "sample_mean": sample_mean,
        "sample_var": sample_var,
    }


# quick test run for n=100 and 10000 sequences
if __name__ == "__main__":
    n = 100
    trials = 10000

    theory = calculate_theoretical_stats(seq_length=n)
    sim = run_simulation(seq_length=n, num_trials=trials)

    print("Theoretical results")
    print(f"E[X] = {theory['e_x']:.5f}")
    print(f"Var(X) = {theory['var_x']:.5f}")
    print(f"E[M] = {theory['e_m']:.5f}")
    print(f"Var(M) = {theory['var_m']:.5f}")

    print(f"\nSimulation results ({trials} sequences, length {n})")
    print(f"Sample mean = {sim['sample_mean']:.5f}")
    print(f"Sample variance = {sim['sample_var']:.5f}")

    # check the difference between theory and simulation
    mean_diff = abs(sim["sample_mean"] - theory["e_m"])
    var_diff = abs(sim["sample_var"] - theory["var_m"])
    print("\nDifference")
    print(f"|Mean diff| = {mean_diff:.5f}")
    print(f"|Variance diff| = {var_diff:.5f}")