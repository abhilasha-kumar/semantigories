import pandas as pd
import re
import numpy as np
import nltk
from tqdm import tqdm
from functools import lru_cache
from itertools import product as iterprod

tqdm.pandas()

# =====================================================
# 0. PHONOLOGY (CMU) HELPERS — pairwise similarity
# =====================================================

try:
    _ = nltk.corpus.cmudict.dict()
except LookupError:
    nltk.download("cmudict")

@lru_cache(maxsize=None)
def wordbreak_cached(s):
    arpabet = nltk.corpus.cmudict.dict()
    s = str(s).lower()

    if s in arpabet:
        return arpabet[s]

    middle = len(s) / 2
    partition = sorted(list(range(len(s))), key=lambda x: (x - middle) ** 2 - x)
    for i in partition:
        pre, suf = (s[:i], s[i:])
        if pre in arpabet and wordbreak_cached(suf) is not None:
            return [x + y for x, y in iterprod(arpabet[pre], wordbreak_cached(suf))]
    return None

def normalized_edit_distance(w1, w2):
    if not w1 or not w2:
        return np.nan
    return round(1 - nltk.edit_distance(w1, w2) / (max(len(w1), len(w2))), 4)

def phon_similarity(word1, word2):
    w1 = re.sub(r"[^a-zA-Z]+", "", str(word1)).lower()
    w2 = re.sub(r"[^a-zA-Z]+", "", str(word2)).lower()

    if w1 == "" or w2 == "":
        return np.nan

    p1 = wordbreak_cached(w1)
    p2 = wordbreak_cached(w2)

    if p1 is None or p2 is None:
        return np.nan

    return normalized_edit_distance(p1[0], p2[0])

# =====================================================
# 1. LOAD MORPHOLEX (Sheets 2–33)
# =====================================================

sheets = pd.read_excel(
    "MorphoLex_en.xlsx",
    sheet_name=list(range(1, 33))
)

morpholex = pd.concat(sheets.values(), ignore_index=True)
morpholex.columns = morpholex.columns.str.strip()

morpholex = morpholex.rename(columns={
    "Word": "word",
    "MorphoLexSegm": "morph"
})

morpholex["word"] = morpholex["word"].astype(str).str.lower()

def split_morphemes(morph_string):
    if pd.isna(morph_string):
        return []

    s = str(morph_string)
    s = s.replace("{", "").replace("}", "").replace("(", "").replace(")", "")
    parts = [p.strip() for p in s.split(">") if p.strip()]

    morphemes = []
    for p in parts:
        toks = re.findall(r"[a-zA-Z]+", p)
        if toks:
            morphemes.extend([t.lower() for t in toks])
    return morphemes

morpholex["morpheme_list"] = morpholex["morph"].apply(split_morphemes)
morph_dict = dict(zip(morpholex["word"], morpholex["morpheme_list"]))

# =====================================================
# 2. HELPERS
# =====================================================

def normalize_keep_spaces(text):
    return re.sub(r"[^\w\s]", "", str(text).lower()).strip()

def normalize_nospace(text):
    return re.sub(r"\s+", "", normalize_keep_spaces(text))

def clean_word(word):
    return re.sub(r"[^a-zA-Z\s]", "", str(word)).strip()

def get_morphemes(word):
    w = normalize_keep_spaces(word)
    if " " in w:
        out = []
        for tok in w.split():
            out.extend(morph_dict.get(tok, [tok]))
        return out
    return morph_dict.get(w, [w])

def morpheme_variants(m):
    m = normalize_nospace(m)
    if not m:
        return set()

    vars_ = {m}
    if len(m) >= 3 and m.endswith("e"):
        vars_.add(m[:-1])
    if len(m) >= 3 and m.endswith("y"):
        vars_.add(m[:-1] + "i")

    vars_.add(m + "s")
    vars_.add(m + "es")
    return vars_

def remove_shared_morphemes_from_surface(original, shared_morphemes, min_residual_len=2):
    w = normalize_keep_spaces(original)

    remove_set = set()
    for m in shared_morphemes:
        remove_set |= morpheme_variants(m)

    remove_list = sorted(remove_set, key=len, reverse=True)

    toks = w.split()
    stripped_tokens = []

    for tok in toks:
        t = tok
        for rm in remove_list:
            t = re.sub(re.escape(rm), "", t, flags=re.IGNORECASE)

        t = t.strip()
        if len(t) < min_residual_len:
            t = ""

        stripped_tokens.append(t)

    out = " ".join([t for t in stripped_tokens if t])
    out = re.sub(r"\s+", " ", out).strip()
    return out

def morpheme_set_with_variants(morph_list):
    s = set()
    for m in morph_list:
        s |= morpheme_variants(m)
    return s

def embedded_fuzzy(word1, word2, morphs1, morphs2):
    w1 = normalize_keep_spaces(word1)
    w2 = normalize_keep_spaces(word2)
    if not w1 or not w2 or w1 == w2:
        return False

    w1_ns = normalize_nospace(w1)
    w2_ns = normalize_nospace(w2)

    if w1 in w2 or w2 in w1 or w1_ns in w2_ns or w2_ns in w1_ns:
        return True

    def whole_word_variants(w):
        w = normalize_nospace(w)
        vars_ = {w}
        if w.endswith("s") and len(w) > 3:
            vars_.add(w[:-1])
        if w.endswith("es") and len(w) > 4:
            vars_.add(w[:-2])
        if w.endswith("e") and len(w) > 3:
            vars_.add(w[:-1])
        return vars_

    for v in whole_word_variants(w1_ns):
        if v and v in w2_ns:
            return True
    for v in whole_word_variants(w2_ns):
        if v and v in w1_ns:
            return True

    set1 = morpheme_set_with_variants(morphs1)
    set2 = morpheme_set_with_variants(morphs2)

    if len(morphs1) <= len(morphs2) and set(morphs1).issubset(set2):
        return True
    if len(morphs2) <= len(morphs1) and set(morphs2).issubset(set1):
        return True

    if len(morphs1) <= len(morphs2) and morpheme_set_with_variants(morphs1).issubset(set2):
        return True
    if len(morphs2) <= len(morphs1) and morpheme_set_with_variants(morphs2).issubset(set1):
        return True

    return False

# =====================================================
# 3. MAIN FUNCTION (+ % shared summaries)
# =====================================================

def process_words_to_morpheme_pairs(input_txt_file, output_csv_label):

    data = pd.read_csv(input_txt_file, sep="\t")
    data.columns = data.columns.str.strip()

    print("Column names found:", data.columns.tolist())
    assert "SID" in data.columns and "entry" in data.columns, \
        "Input file must have 'SID' and 'entry' columns."

    data["entry"] = data["entry"].astype(str).apply(clean_word).str.lower()
    data["Order"] = data.groupby("SID").cumcount()

    data_sorted = data.sort_values(by=["SID", "Order"])
    data_sorted["Next_entry"] = data_sorted.groupby("SID")["entry"].shift(-1)

    pairs = data_sorted.dropna(subset=["Next_entry"]).copy()
    pairs = pairs.rename(columns={"entry": "Word1", "Next_entry": "Word2"})[["SID", "Word1", "Word2"]]
    pairs = pairs[pairs["Word1"] != pairs["Word2"]].copy()

    # Morphemes
    pairs["Morphemes1"] = pairs["Word1"].progress_apply(get_morphemes)
    pairs["Morphemes2"] = pairs["Word2"].progress_apply(get_morphemes)

    # Shared morphemes (exact intersection)
    def compute_shared(row):
        return sorted(list(set(row["Morphemes1"]).intersection(set(row["Morphemes2"]))))

    pairs["All_Shared_Morphemes"] = pairs.progress_apply(compute_shared, axis=1)

    # Split shared morphemes into FREE vs BOUND
    def split_shared_free_bound(row):
        shared = row["All_Shared_Morphemes"]
        tokset = set(normalize_keep_spaces(row["Word1"]).split()) | set(normalize_keep_spaces(row["Word2"]).split())
        shared_free = [m for m in shared if m in tokset]
        shared_bound = [m for m in shared if m not in tokset]
        return pd.Series({
            "Shared_Free_Morphemes": shared_free,
            "Shared_Bound_Morphemes": shared_bound
        })

    pairs[["Shared_Free_Morphemes", "Shared_Bound_Morphemes"]] = pairs.progress_apply(
        split_shared_free_bound, axis=1
    )

    # Stripped words
    def compute_stripped(row):
        shared = row["All_Shared_Morphemes"]
        w1s = remove_shared_morphemes_from_surface(row["Word1"], shared)
        w2s = remove_shared_morphemes_from_surface(row["Word2"], shared)
        return pd.Series({"Word1_stripped": w1s, "Word2_stripped": w2s})

    pairs[["Word1_stripped", "Word2_stripped"]] = pairs.progress_apply(compute_stripped, axis=1)

    # Embedded
    def compute_embedded(row):
        return embedded_fuzzy(row["Word1"], row["Word2"], row["Morphemes1"], row["Morphemes2"])

    pairs["Full_Word_Embedded"] = pairs.progress_apply(compute_embedded, axis=1)

    # Phonological similarity (original + stripped)
    pairs["PhonSim_original"] = pairs.progress_apply(
        lambda r: phon_similarity(r["Word1"], r["Word2"]),
        axis=1
    )

    pairs["PhonSim_stripped"] = pairs.progress_apply(
        lambda r: phon_similarity(r["Word1_stripped"], r["Word2_stripped"]),
        axis=1
    )

    # -------------------------------------------------
    #  % shared morphemes (overall, free, bound)
    # -------------------------------------------------
    def compute_shared_percents(row):
        s1 = set(row["Morphemes1"])
        s2 = set(row["Morphemes2"])
        union_n = len(s1.union(s2))

        all_shared_n = len(set(row["All_Shared_Morphemes"]))
        free_shared_n = len(set(row["Shared_Free_Morphemes"]))
        bound_shared_n = len(set(row["Shared_Bound_Morphemes"]))

        if union_n == 0:
            return pd.Series({
                "Pct_Shared_All": np.nan,
                "Pct_Shared_Free": np.nan,
                "Pct_Shared_Bound": np.nan,
                "Pct_Shared_Free_of_Shared": np.nan,
                "Pct_Shared_Bound_of_Shared": np.nan
            })

        pct_all = all_shared_n / union_n
        pct_free = free_shared_n / union_n
        pct_bound = bound_shared_n / union_n

        # composition of the shared set itself
        if all_shared_n == 0:
            pct_free_of_shared = np.nan
            pct_bound_of_shared = np.nan
        else:
            pct_free_of_shared = free_shared_n / all_shared_n
            pct_bound_of_shared = bound_shared_n / all_shared_n

        return pd.Series({
            "Pct_Shared_All": round(pct_all, 4),
            "Pct_Shared_Free": round(pct_free, 4),
            "Pct_Shared_Bound": round(pct_bound, 4),
            "Pct_Shared_Free_of_Shared": round(pct_free_of_shared, 4) if not np.isnan(pct_free_of_shared) else np.nan,
            "Pct_Shared_Bound_of_Shared": round(pct_bound_of_shared, 4) if not np.isnan(pct_bound_of_shared) else np.nan
        })

    pairs[[
        "Pct_Shared_All",
        "Pct_Shared_Free",
        "Pct_Shared_Bound",
        "Pct_Shared_Free_of_Shared",
        "Pct_Shared_Bound_of_Shared"
    ]] = pairs.progress_apply(compute_shared_percents, axis=1)

    # Save per-pair output
    output_file = f"{output_csv_label}_morpheme_pairs.csv"
    pairs.to_csv(output_file, index=False)
    print(f"✅ Saved pairs to {output_file}")

    # -------------------------------------------------
    # overall summary percentages 
    # -------------------------------------------------
    overall_union = pairs.progress_apply(
        lambda r: len(set(r["Morphemes1"]).union(set(r["Morphemes2"]))), axis=1
    )

    overall_shared_all = pairs["All_Shared_Morphemes"].apply(lambda x: len(set(x)))
    overall_shared_free = pairs["Shared_Free_Morphemes"].apply(lambda x: len(set(x)))
    overall_shared_bound = pairs["Shared_Bound_Morphemes"].apply(lambda x: len(set(x)))

    denom = overall_union.sum()

    summary = {
        "output_label": output_csv_label,
        "n_pairs": int(len(pairs)),
        "sum_union_morphemes": int(denom),
        "sum_shared_all": int(overall_shared_all.sum()),
        "sum_shared_free": int(overall_shared_free.sum()),
        "sum_shared_bound": int(overall_shared_bound.sum()),
        "overall_pct_shared_all": float(overall_shared_all.sum() / denom) if denom > 0 else np.nan,
        "overall_pct_shared_free": float(overall_shared_free.sum() / denom) if denom > 0 else np.nan,
        "overall_pct_shared_bound": float(overall_shared_bound.sum() / denom) if denom > 0 else np.nan,
        "overall_pct_free_of_shared": float(overall_shared_free.sum() / overall_shared_all.sum()) if overall_shared_all.sum() > 0 else np.nan,
        "overall_pct_bound_of_shared": float(overall_shared_bound.sum() / overall_shared_all.sum()) if overall_shared_all.sum() > 0 else np.nan
    }

    summary_df = pd.DataFrame([summary])
    summary_file = f"{output_csv_label}_morpheme_summary.csv"
    summary_df.to_csv(summary_file, index=False)
    print(f"✅ Saved summary to {summary_file}")

    return output_file, summary_file


# =====================================================
# 4. RUN
# =====================================================

process_words_to_morpheme_pairs("occupations_example.txt", "occupations")
