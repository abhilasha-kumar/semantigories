import pandas as pd
import numpy as np
import difflib
import nltk
import sys
import os

''' Global Variables and Parameters '''

category = sys.argv[1]
fluency_lists_path = f'./fluency_lists_snafu_thresholded/semantigories_{category}_thresholded.csv'
vocabulary_path = f'../forager_semantigories/data/lexical_data/{category}/vocab.csv'
if 'fluency_lists_snafu_corrected' not in os.listdir():
    os.makedirs('fluency_lists_snafu_corrected')
    
''' Main'''
# Load fluency list
fluency_lists = pd.read_csv(fluency_lists_path, header=0)
# Load vocabulary
vocabulary = pd.read_csv(vocabulary_path).T.values.tolist()[0]

print(f"Category: {category}")
print(f"Number of unique IDs: {len(fluency_lists['id'].unique())}")
print(f"Number of unique items: {len(fluency_lists['item'].unique())}")
print(f"Total number of items: {len(fluency_lists)}")
# corrected fluency list 
corrected_fluency_lists = []
edit_distances = []
fluency_list_items = []

for i, row in fluency_lists.iterrows():
    if i % 1000 == 0:
        print(f"i: {i}")
    word = row['item'].lower()
    closest_words = difflib.get_close_matches(word, vocabulary,1)

    try:
        if nltk.edit_distance(word, closest_words[0]) > 2:
            closest_word = 'null'
            edit_distances.append(nltk.edit_distance(word, closest_words))
        else:
            closest_word = closest_words[0]
            edit_distances.append(nltk.edit_distance(word, closest_word))
    except:
        closest_word = 'null'
        edit_distances.append(-999)
    corrected_fluency_lists.append(closest_word)
    fluency_list_items.append(word)

fluency_lists['corrected_item'] = corrected_fluency_lists
fluency_lists['edit_distance'] = edit_distances
fluency_lists['fluency_list_item'] = fluency_list_items
fluency_lists = fluency_lists[['id', 'corrected_item','fluency_list_item','edit_distance','listnum']]

fluency_lists.to_csv(f'./fluency_lists_snafu_corrected/semantigories_{category}_fluency_corrected.csv', index=False)
