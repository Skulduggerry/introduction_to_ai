from random import choice

import numpy as np
from numpy.ma.core import concatenate
from numpy.random import Generator, PCG64

# Random number generator
# Initialize with a fixed seed for reproducibility to ensure consistent results across runs
rng = Generator(PCG64(42))


def task_1_load_all_ikea_names() -> list[str]:
    """
    Task 1: Load all IKEA names from CSV and normalize them.

    Reads the 'ikea-names.csv' file, extracts the first column (the name),
    and returns a list of strings.

    Returns:
        list[str]: A list of IKEA product names.
    """
    # Read the CSV file using a context manager to ensure the file is closed properly
    with open('ikea-names.csv', 'r', encoding='utf-8') as f:
        lines = f.readlines()

    # Iterate through each line, split by comma, and take the first column (the name)
    result = set()
    for line in lines:
        # Ensure the line is not empty before splitting to avoid index errors
        if line:
            idx = line.index(",")
            result.add(line[:idx])
    return sorted(list(result))


def test_task_1_output(all_ikea_names: list[str]) -> None:
    """
    Helper function to display results for Task 1.

    Args:
        all_ikea_names: The list of names loaded from the CSV.
    """
    print(f'First twenty names: {all_ikea_names[:20]}')
    print(f'Total names: {len(all_ikea_names)}')


def task_2_build_character_inventory(
        all_ikea_names: list[str]
) -> tuple[list[str], dict[str, int], dict[int, str]]:
    """
    Task 2: Build character inventory (Vocabulary) and mapping dictionaries.

    Collects all unique characters from the dataset, sorts them, and adds a
    special token '.' to represent both Beginning Of Sequence (BOS) and
    End Of Sequence (EOS).

    Args:
        all_ikea_names: List of names to analyze.

    Returns:
        character_inventory: Sorted list of unique characters including '.'.
        str_to_idx: Dictionary mapping characters to integer indices.
        idx_to_str: Dictionary mapping integer indices back to characters.
    """
    # Collect all unique characters from the dataset
    # Join all names into a single string, convert to set for uniqueness, then sort
    concatenated = "".join(all_ikea_names)
    character_inventory = sorted(list(dict.fromkeys(concatenated)))

    print(f'Initial character count: {len(character_inventory)}')
    print(f'Characters: {character_inventory}')

    # Add "." to position zero
    # This special character acts as both Beginning Of Sequence (BOS) and End Of Sequence (EOS)
    character_inventory.insert(0, ".")

    print(f'Inventory count after adding BOS/EOS: {len(character_inventory)}')
    print(f'Updated inventory: {character_inventory}')

    # Create string-to-index and index-to-string mappings
    # This allows us to convert characters to integers for matrix operations
    string_to_index: dict[str, int] = {val: idx for idx, val in enumerate(character_inventory)}
    index_to_string: dict[int, str] = {idx: val for idx, val in enumerate(character_inventory)}

    return character_inventory, string_to_index, index_to_string


def test_task_2(_str_to_idx: dict[str, int],
                _idx_to_str: dict[int, str]) -> None:
    """
    Helper function to display mappings for Task 2.

    Args:
        _str_to_idx: The character-to-index mapping.
        _idx_to_str: The index-to-character mapping.
    """
    print(f'str_to_idx: {_str_to_idx}')
    print(f'idx_to_str: {_idx_to_str}')


def task_3_create_cond_prob_matrix(
        all_ikea_names: list[str],
        character_inventory: list[str],
        str_to_idx: dict[str, int]
) -> np.ndarray:
    """
    Task 3: Create Bigram Conditional Probability Matrix.

    Counts character transitions (bigrams) across all names, applies
    Laplace smoothing (add-one smoothing) to prevent zero probabilities,
    and normalizes rows to create a conditional probability distribution.

    Args:
        all_ikea_names: List of names to count transitions from.
        character_inventory: List of unique characters (vocabulary).
        str_to_idx: Mapping from character to integer index.

    Returns:
        np.ndarray: A 2D matrix where entry [i, j] represents P(char_j | char_i).
    """
    # Initialize a matrix to store counts of character transitions (bigrams)
    # Dimensions are based on the size of the character inventory
    # Use "add-one" smoothing (Laplace smoothing)!
    # Every value in the bigram count matrix is increased artificially by one.
    # This prevents zero probabilities for unseen transitions during generation.
    n = len(character_inventory)
    bigram_count_matrix = np.ones((n, n), dtype=np.int32)

    # Iterate through each name to count character transitions
    for name in all_ikea_names:
        # Prepend and append '.' to mark start and end of the sequence
        current_name_chars = "." + name + "."

        # Zip creates pairs of (current_char, next_char)
        # Example: ['.', 'a', 'b', '.'] -> ('.', 'a'), ('a', 'b'), ('b', '.')
        for ch1, ch2 in zip(current_name_chars, current_name_chars[1:]):
            idx1 = str_to_idx[ch1]
            idx2 = str_to_idx[ch2]
            # Increment the count for this specific transition
            bigram_count_matrix[idx1][idx2] += 1

    # print(bigram_count_matrix) # Optional: Debugging output

    # Now pre-compute the conditional probs for each row

    # Normalize each row so that the probabilities sum to 1.0
    # sum(1, keepdims=True) sums across columns (axis 1) while keeping dimensions for broadcasting
    return bigram_count_matrix / bigram_count_matrix.sum(axis=1, keepdims=True)


def test_task_3(cond_prob_matrix: np.ndarray) -> None:
    """
    Helper function to display the probability matrix for Task 3.

    Args:
        cond_prob_matrix: The normalized conditional probability matrix.
    """
    print(cond_prob_matrix)


def task_4_generate_new_names(
        str_to_idx: dict[str, int],
        character_inventory: list[str],
        cond_probs_matrix: np.ndarray,
        generated_names: int = 10) -> None:
    """
    Task 4: Generate random "names" using the Bigram Model.

    Uses the Markov chain property of the probability matrix to sample
    characters sequentially until the End Of Sequence (EOS) token is reached.

    Args:
        str_to_idx: Mapping from character to integer index.
        character_inventory: List of unique characters.
        cond_probs_matrix: The conditional probability matrix.
        generated_names: Number of names to generate.
    """
    # Loop to generate the specified number of new names
    for i in range(generated_names):
        # Start generation from the BOS token (index 0)

        generated_name = ""
        current_index = 0

        while True:
            # Get the probability distribution for the next character based on current index
            prob_dist_over_next_char = cond_probs_matrix[current_index]

            # Sample the next character based on the probability distribution
            # rng.choice selects an item from character_inventory weighted by probability p
            sampled_char: str = rng.choice(character_inventory, size=1, p=prob_dist_over_next_char).item()

            # If we sampled the EOS token (index 0), stop generating this name
            current_index = str_to_idx[sampled_char]
            if current_index == 0:
                break

            # Update current index to the index of the sampled character
            generated_name += sampled_char

        # Print the generated name
        print(generated_name)


def main():
    """
    Main execution function to orchestrate the Bigram Model workflow.
    """
    # Execute Task 1: Load data
    all_ikea_names: list[str] = task_1_load_all_ikea_names()
    # test it
    test_task_1_output(all_ikea_names)

    # Execute Task 2: Build vocabulary
    character_inventory, str_to_idx, index_to_str = task_2_build_character_inventory(all_ikea_names)
    # test it
    test_task_2(str_to_idx, index_to_str)

    # Execute Task 3: Build probability matrix
    cond_prob_matrix: np.ndarray = task_3_create_cond_prob_matrix(all_ikea_names, character_inventory, str_to_idx)
    test_task_3(cond_prob_matrix)

    # Execute Task 4: Generate names
    task_4_generate_new_names(str_to_idx, character_inventory, cond_prob_matrix, 25)


if __name__ == '__main__':
    main()
