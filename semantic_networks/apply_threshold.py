import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
import os

''' 
We manipulate the threshold based on:
    - The number of fluency lists of length greater than 8 for each category
'''

if 'fluency_lists_snafu_thresholded' not in os.listdir():
    os.makedirs('fluency_lists_snafu_thresholded')
    
category = sys.argv[1]

print(f"Category: {category}")
filepath = f"./fluency_lists_snafu/semantigories_{category}_fluency.csv"
# Get unique ids
fluency_lists = pd.read_csv(filepath)
unique_ids = fluency_lists['id'].unique()
print("Number of unique ids before thresholding: ", len(unique_ids))
fluency_data = []
for id in unique_ids:
    fluency_list = fluency_lists[fluency_lists['id'] == id]['item'].values.tolist()
    if len(fluency_list) > 8:
        fluency_data.append(fluency_lists[fluency_lists['id'] == id])
fluency_data = pd.concat(fluency_data)
fluency_data = fluency_data[['id', 'item','listnum']]
print("Number of unique ids after thresholding (len < 8): ", len(fluency_data['id'].unique()))
fluency_data.to_csv(f"./fluency_lists_snafu_thresholded/semantigories_{category}_thresholded.csv", index=False)

