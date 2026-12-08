from pathlib import Path

from modules.mass import calculate_protein_mass
from modules.probability import calculate_theoretical_stats, run_simulation


def main():
    """Runs all parts of the assignment and saves results to output folder"""
    # collect all output lines here so we can print and save them
    report_lines = []

    # test cases
    report_lines.append("PROTEIN MASS TESTS")
    valid_tests = ["SKADYEK", "skadyek"]
    for seq in valid_tests:
        mass = calculate_protein_mass(seq)
        report_lines.append(f"Input '{seq}' -> {mass:.5f} Da")

    # check invalid inputs to make sure our error handling works
    invalid_tests = ["SKAD1EK", "SKAXEK", ""]
    for seq in invalid_tests:
        try:
            calculate_protein_mass(seq)
        except ValueError as err:
            report_lines.append(f"Input '{seq}' -> {err}")

    # combinatorics check
    report_lines.append("\nCOMBINATORICS")
    report_lines.append(f"20^5 = {20**5:,}")
    report_lines.append(f"20^10 = {20**10:,}")

    # theoretical stats and monte carlo simulation
    n = 100
    trials = 10000
    theory = calculate_theoretical_stats(seq_length=n)
    sim = run_simulation(seq_length=n, num_trials=trials)

    report_lines.append("\nPROBABILITY AND SIMULATION")
    report_lines.append(f"Parameters -> length n = {n}, trials = {trials}")
    report_lines.append(f"Theoretical E[X] = {theory['e_x']:.5f}")
    report_lines.append(f"Theoretical Var(X) = {theory['var_x']:.5f}")
    report_lines.append(f"Theoretical E[M] = {theory['e_m']:.5f}")
    report_lines.append(f"Theoretical Var(M) = {theory['var_m']:.5f}")
    report_lines.append(f"Simulation mean = {sim['sample_mean']:.5f}")
    report_lines.append(f"Simulation var = {sim['sample_var']:.5f}")

    mean_diff = abs(sim["sample_mean"] - theory["e_m"])
    var_diff = abs(sim["sample_var"] - theory["var_m"])
    report_lines.append(f"|Mean diff| = {mean_diff:.5f}")
    report_lines.append(f"|Variance diff| = {var_diff:.5f}")

    # join all lines into one big text block and print it
    full_report = "\n".join(report_lines)
    print(full_report)

    # make sure the output folder exists and save results.txt inside it
    base_dir = Path(__file__).resolve().parent
    output_dir = base_dir / "output"
    output_dir.mkdir(exist_ok=True)

    output_file = output_dir / "results.txt"
    output_file.write_text(full_report, encoding="utf-8")
    print(f"\nSaved results to {output_file}")

    # optional interactive check at the end
    user_seq = input("\nEnter a sequence to check (Enter to exit) -> ").strip()
    if user_seq:
        try:
            user_mass = calculate_protein_mass(user_seq)
            print(f"Mass -> {user_mass:.5f} Da")
        except ValueError as err:
            print(err)


if __name__ == "__main__":
    main()