# monoisotopic mass table from rosalind prtm (water subtracted)
MONOISOTOPIC_MASS_TABLE = {
    "A": 71.03711,
    "C": 103.00919,
    "D": 115.02694,
    "E": 129.04259,
    "F": 147.06841,
    "G": 57.02146,
    "H": 137.05891,
    "I": 113.08406,
    "K": 128.09496,
    "L": 113.08406,
    "M": 131.04049,
    "N": 114.04293,
    "P": 97.05276,
    "Q": 128.05858,
    "R": 156.10111,
    "S": 87.03203,
    "T": 101.04768,
    "V": 99.06841,
    "W": 186.07931,
    "Y": 163.06333,
}


def calculate_protein_mass(sequence: str) -> float:
    """Calculates the total monoisotopic mass of a protein sequence"""
    # clean up spaces and make everything uppercase
    cleaned_seq = sequence.strip().upper()

    # make sure the sequence is not empty
    if not cleaned_seq:
        raise ValueError("Error - input sequence is empty")

    total_mass = 0.0

    # check every character in the sequence and add up the masses
    for position, aa in enumerate(cleaned_seq, start=1):
        # if we find a weird character, stop and show where it is
        if aa not in MONOISOTOPIC_MASS_TABLE:
            raise ValueError(
                f"Error - invalid symbol '{aa}' at position {position} "
                f"Only 20 standard amino acids are allowed"
            )
        total_mass += MONOISOTOPIC_MASS_TABLE[aa]

    return total_mass


# this part only runs when we execute the file directly
if __name__ == "__main__":
    # quick test using the example from the task
    test_seq = "SKADYEK"
    test_mass = calculate_protein_mass(test_seq)
    print(f"Sample test ({test_seq}) -> {test_mass:.5f}")

    # let the user type their own sequence and catch any typos
    user_input = input("\nEnter a protein sequence -> ")
    try:
        result = calculate_protein_mass(user_input)
        print(f"Total mass -> {result:.5f}")
    except ValueError as error:
        print(error)
