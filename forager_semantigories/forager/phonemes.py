import pandas as pd
import re
import nltk
from itertools import product as iterprod
from tqdm import tqdm

tqdm.pandas()

# Class to handle CMU dict phoneme lookup
class phonology_funcs:
    @staticmethod
    def wordbreak(s):
        try:
            arpabet = nltk.corpus.cmudict.dict()
        except LookupError:
            nltk.download('cmudict')
            arpabet = nltk.corpus.cmudict.dict()

        s = s.lower()
        if s in arpabet:
            return arpabet[s]

        middle = len(s) / 2
        partition = sorted(list(range(len(s))), key=lambda x: (x - middle) ** 2 - x)
        for i in partition:
            pre, suf = (s[:i], s[i:])
            if pre in arpabet and phonology_funcs.wordbreak(suf) is not None:
                return [x + y for x, y in iterprod(arpabet[pre], phonology_funcs.wordbreak(suf))]

        return None

# Clean non-letter characters
def clean_word(word):
    return re.sub(r'[^a-zA-Z]', '', word)

# Remove stress digits from ARPAbet phonemes
def remove_stress(phoneme_list):
    return [p[:-1] if p[-1].isdigit() else p for p in phoneme_list]

# Find longest shared phoneme sequence
def longest_shared_phoneme_sequence(p1, p2, min_len=1):
    if not p1 or not p2:
        return 0
    max_len = 0
    for i in range(len(p1)):
        for j in range(len(p2)):
            match_len = 0
            while (
                i + match_len < len(p1)
                and j + match_len < len(p2)
                and p1[i + match_len] == p2[j + match_len]
            ):
                match_len += 1
                if match_len >= min_len:
                    max_len = max(max_len, match_len)
    return max_len

# Main processing function
def process_words_to_phoneme_pairs(input_txt_file, output_csv_label):
    data = pd.read_csv(input_txt_file, sep="\t")
    data.columns = data.columns.str.strip() 
    print("Column names found:", data.columns.tolist())
    assert 'id' in data.columns and 'entry' in data.columns, "Input file must have 'id' and 'entry' columns."

    # Clean entries
    data['entry'] = data['entry'].astype(str).apply(clean_word)

    # Track order within SID
    data['Order'] = data.groupby('id').cumcount()

    # Create word pairs
    data_sorted = data.sort_values(by=['id', 'Order'])
    data_sorted['Next_entry'] = data_sorted.groupby('id')['entry'].shift(-1)

    # Drop incomplete pairs
    pairs = data_sorted.dropna(subset=['Next_entry'])
    pairs = pairs.rename(columns={'entry': 'Word1', 'Next_entry': 'Word2'})[['id', 'Word1', 'Word2']]

    # Lookup phonemes
    pairs['Phonemes1'] = pairs['Word1'].progress_apply(lambda w: phonology_funcs.wordbreak(w))
    pairs['Phonemes2'] = pairs['Word2'].progress_apply(lambda w: phonology_funcs.wordbreak(w))

    # Compute shared phonemes
    def compute_shared_phonemes(row):
        p1 = row['Phonemes1'][0] if isinstance(row['Phonemes1'], list) else []
        p2 = row['Phonemes2'][0] if isinstance(row['Phonemes2'], list) else []

        p1 = remove_stress(p1)
        p2 = remove_stress(p2)

        return longest_shared_phoneme_sequence(p1, p2, min_len=1)

    pairs['Shared_Cont_Phonemes'] = pairs.progress_apply(compute_shared_phonemes, axis=1)

    # Output
    output_file = f"{output_csv_label}_phoneme_pairs.csv"
    pairs.to_csv(output_file, index=False)
    print(f"✅ Saved to {output_file}")
    return output_file

# Example 
process_words_to_phoneme_pairs("C:/Users/c.hambric/OneDrive - Bowdoin College\Documents/semantigories_cogsci/forager_semantigories/data/fluency_lists/semantigories_Animals_fluency.txt", "animals")
process_words_to_phoneme_pairs("C:/Users/c.hambric/OneDrive - Bowdoin College\Documents/semantigories_cogsci/forager_semantigories/data/fluency_lists/semantigories_Occupations_fluency.txt", "occupations")
process_words_to_phoneme_pairs("C:/Users/c.hambric/OneDrive - Bowdoin College\Documents/semantigories_cogsci/forager_semantigories/data/fluency_lists/semantigories_Beach_fluency.txt", "beach")
process_words_to_phoneme_pairs("C:/Users/c.hambric/OneDrive - Bowdoin College\Documents/semantigories_cogsci/forager_semantigories/data/fluency_lists/semantigories_Classroom_fluency.txt", "classroom")
process_words_to_phoneme_pairs("C:/Users/c.hambric/OneDrive - Bowdoin College\Documents/semantigories_cogsci/forager_semantigories/data/fluency_lists/semantigories_Excuses_fluency.txt", "excuses")
process_words_to_phoneme_pairs("C:/Users/c.hambric/OneDrive - Bowdoin College\Documents/semantigories_cogsci/forager_semantigories/data/fluency_lists/semantigories_Burning_Home_fluency.txt", "burning_home")
