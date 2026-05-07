import snafu
import numpy as np
import os, sys
import pandas as pd
import pickle


category = sys.argv[1]

if 'estimated_networks_final' not in os.listdir():
    os.makedirs('estimated_networks_final')

outpath = f"./estimated_networks_final/semantigories_{category}_uinvite.csv"
filepath = f"./fluency_lists_snafu_thresholded/semantigories_{category}_thresholded.csv"

# These fitting parameters are used for U-INVITE and/or Conceptual Network
fitinfo = snafu.Fitinfo({
        'cn_alpha': 0.05,                   # p-value for deciding if two nodes occur together more than chance. Goni et al (2011) Table 1 \alpha
        'cn_windowsize': 2,                 # Do two items in a list co-occur? See Goni et al (2011) Fig 1
        'cn_threshold': 2,                  # At least this many co-occurrences to add an edge. See Goni et al (2011) Table 1 'Hits'
        })

# read in data from file, flattening all participants together
fluencydata = snafu.load_fluency_data(filepath,
                removePerseverations=True,
                hierarchical=False)

print(f"Estimating U-INVITE Network for {category}")
graph = snafu.uinvite(fluencydata.Xs, numnodes=fluencydata.groupnumnodes, fitinfo=fitinfo)
print('Estimated U-INVITE Network')

graph_df = pd.DataFrame(graph[0], columns=fluencydata.items.values(), index=fluencydata.items.values())
graph_df.to_csv(outpath, index=True)
