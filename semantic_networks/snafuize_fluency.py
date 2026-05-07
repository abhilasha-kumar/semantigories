import pandas as pd
import numpy as np
import os

''' Global Variables and Paths '''
categories = ['animals', 'beach', 'burning_home', 'classroom', 'excuses', 'occupations']

if 'fluency_lists_snafu' not in os.listdir():
    os.makedirs('fluency_lists_snafu')
''' Main '''
for category in categories:
    print(f"Category: {category}")
    category_capitalized = category.capitalize()
    path = f'../forager_semantigories/data/fluency_lists/semantigories_{category_capitalized}_fluency.txt'
    outpath = f'./fluency_lists_snafu/semantigories_{category_capitalized}_fluency.csv'
    fluency_df = pd.read_csv(path, sep='\t', header=0)
    fluency_df['listnum'] = 1
    fluency_df = fluency_df.rename(columns={'entry': 'item','SID': 'id'})
    fluency_df = fluency_df[['id', 'item', 'listnum']]
    print(fluency_df)
    fluency_df.to_csv(outpath, index=False)



