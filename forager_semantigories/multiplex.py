import sys
import numpy as np
import scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors
import igraph as ig
import pandas as pd
from sklearn.manifold import SpectralEmbedding
import matplotlib.pyplot as plt
import networkx as nx
# -------------------------
# parameters
# -------------------------

BETA = 0.3     # frequency hubness
OMEGA = None  # auto-set from median edge weight

# -------------------------
# utilities
# -------------------------

def knn_graph(sim, k):
    """Build symmetric kNN graph from similarity matrix."""
    D = 1 - sim
    nn = NearestNeighbors(n_neighbors=k+1, metric="precomputed")
    nn.fit(D)
    _, idx = nn.kneighbors(D)

    N = sim.shape[0]
    rows, cols, data = [], [], []

    for i in range(N):
        for j in idx[i,1:]:
            rows.extend([i,j])
            cols.extend([j,i])
            data.extend([sim[i,j], sim[j,i]])

    return sp.csr_matrix((data,(rows,cols)), shape=(N,N))


def normalize_freq(logf):
    f = np.exp(logf)
    return f / f.mean()


def apply_frequency(A, freq, beta):
    w = freq**beta
    return A.multiply(w[:,None]).multiply(w[None,:])


def supra_adjacency(A, B, omega):
    N = A.shape[0]
    I = sp.identity(N) * omega
    top = sp.hstack([A, I])
    bot = sp.hstack([I, B])
    return sp.vstack([top, bot])

def compute_graph_stats(G):
    """Compute unweighted & weighted path lengths, clustering, modularity, degree"""
    # focus on largest component
    G = G.connected_components().giant()
    
    # weighted distance = inverse weight
    G.es["distance"] = [1.0/w if w>0 else np.inf for w in G.es["weight"]]

    cl = G.community_leiden(weights="weight")

    stats = {
        "N_nodes": G.vcount(),
        "avg_degree": np.mean(G.degree()),
        "clustering": G.transitivity_avglocal_undirected(weights="weight"),
        "path_length_unweighted": G.average_path_length(weights=None),
        "path_length_weighted": G.average_path_length(weights="distance"),
        "modularity": cl.modularity
    }
    return stats

def restrict_to_used_words(domain, S_sem, S_phon, logf):
    # load vocab (row number = matrix index)
    vocab = pd.read_csv(f"data/lexical_data/{domain}/vocab.csv")
    vocab = vocab.rename(columns={"vocab": "word"})
    vocab["index"] = vocab.index

    used = pd.read_csv(
        f"data/lexical_data/{domain}/{domain}_used_words.txt",
        header=None, names=["word"]
    )

    vocab_used = vocab.merge(used, on="word", how="inner").sort_values("index")
    word_to_node = dict(zip(vocab_used.word, range(len(vocab_used))))

    #used["word"] = used["word"].str.lower().str.strip()

    # find which indices to keep
    keep = vocab.merge(used, on="word", how="inner").sort_values("index")
    keep_idx = keep["index"].values

    print(f"Restricting to {len(keep_idx)} words actually produced")

    return (
        S_sem[np.ix_(keep_idx, keep_idx)],
        S_phon[np.ix_(keep_idx, keep_idx)],
        logf[keep_idx],
        word_to_node
    )


def embed_graph(W, n_components=2):
    emb = SpectralEmbedding(
        n_components=n_components,
        affinity="precomputed",
        random_state=0
    )
    return emb.fit_transform(W.toarray())



def plot_network(coords, W, title="Semantic network", show_edges=True):
    plt.figure(figsize=(10,10))
    
    # draw nodes
    plt.scatter(coords[:,0], coords[:,1], s=10, c='black', alpha=0.5)
    
    if show_edges:
        # get the nonzero indices of the adjacency matrix
        rows, cols = W.nonzero()
        for i,j in zip(rows, cols):
            if i < j:  # avoid double-plotting
                plt.plot([coords[i,0], coords[j,0]],
                         [coords[i,1], coords[j,1]],
                         c='gray', alpha=0.2, linewidth=0.5)
    
    plt.title(title)
    plt.axis("off")

def plot_multiplex_with_fluency(coords_sem, W_sem, coords_phon, W_phon, fluency, word_to_node):
    """
    Side-by-side plots of semantic and phonological networks.
    Fluency path is overlaid on each network.
    """
    fig, axes = plt.subplots(1, 2, figsize=(18, 9))
    layers = [("Semantic", coords_sem, W_sem, 'lightcoral', coords_sem),
              ("Phonological", coords_phon, W_phon, 'lightsteelblue', coords_phon)]

    for ax, (name, coords, W, edge_color, path_coords) in zip(axes, layers):
        # draw edges
        rows, cols = W.nonzero()
        for i, j in zip(rows, cols):
            if i < j:
                ax.plot([coords[i,0], coords[j,0]],
                        [coords[i,1], coords[j,1]],
                        c=edge_color, alpha=0.05, lw=0.5)

        # draw all nodes
        ax.scatter(coords[:,0], coords[:,1], s=5, c='black', alpha=0.5, zorder=1)

        # overlay fluency path
        path = [word_to_node[w] for w in fluency if w in word_to_node]
        xy = path_coords[path]  # embedding coordinates for the layer

        for i in range(len(xy)-1):
            ax.annotate("",
                        xy=xy[i+1], xytext=xy[i],
                        arrowprops=dict(arrowstyle="->", color='red', lw=1, shrinkA=0, shrinkB=0))

        # highlight start node
        ax.scatter(xy[0,0], xy[0,1], s=100, c='purple', zorder=5, label="start")

        # label words
        for i, w in enumerate(fluency):
            if w in word_to_node:
                ax.text(xy[i,0], xy[i,1], w, fontsize=10)

        ax.set_title(f"{name} Network with Fluency")
        ax.axis("off")

    plt.tight_layout()
    plt.show()

def plot_two_fluency_side_by_side(coords_sem, W_sem, fluency1, fluency2, word_to_node):
    """
    Plots the semantic network side by side for two individuals' fluency lists.
    Each panel shows the network and the individual's trajectory.
    """
    fig, axes = plt.subplots(1, 2, figsize=(18, 9))
    fluencies = [("High Coverage", fluency1), ("Low Coverage", fluency2)]
    
    # Precompute edges for efficiency
    rows, cols = W_sem.nonzero()
    edges = [(i,j) for i,j in zip(rows, cols) if i<j]

    for ax, (label, fluency) in zip(axes, fluencies):
        # draw edges faintly
        for i,j in edges:
            ax.plot([coords_sem[i,0], coords_sem[j,0]],
                    [coords_sem[i,1], coords_sem[j,1]],
                    c='lightcoral', alpha=0.05, lw=0.5)
        
        # draw all nodes
        ax.scatter(coords_sem[:,0], coords_sem[:,1], s=5, c='black', alpha=0.1, zorder=1)

        # overlay fluency path
        path = [word_to_node[w] for w in fluency if w in word_to_node]
        xy = coords_sem[path]

        for i in range(len(xy)-1):
            ax.annotate("",
                        xy=xy[i+1], xytext=xy[i],
                        arrowprops=dict(arrowstyle="->", color='black', lw=1, shrinkA=0, shrinkB=0))

        # highlight start node
        ax.scatter(xy[0,0], xy[0,1], s=100, c='purple', zorder=5, label="start")

        # optional: label words
        for i, w in enumerate(fluency):
            if w in word_to_node:
                ax.text(xy[i,0], xy[i,1], w, fontsize=10,  fontweight='bold')

        ax.set_title(f"{label} Fluency Trajectory")
        ax.axis("off")

    plt.tight_layout()
    plt.show()




def pathfinder_from_distance(D):
    """
    Build a PathFinder network from a distance matrix.
    Returns a binary adjacency matrix.
    """
    N = D.shape[0]
    G = nx.Graph()
    G.add_nodes_from(range(N))
    
    # add all weighted edges
    for i in range(N):
        for j in range(i+1, N):
            G.add_edge(i, j, weight=D[i,j])
    
    # MST-based PathFinder: union of minimal spanning trees
    def MST_pathfinder(G):
        NG = nx.Graph()
        NG.add_nodes_from(G.nodes())
        edges = sorted(((G[u][v]['weight'], u, v) for u, v in G.edges()), key=lambda x: x[0])
        
        clusters = {node: node for node in G.nodes()}
        while edges:
            w, a, b = edges[0]
            same_cluster = clusters[a] == clusters[b]
            
            # collect all edges with this minimal weight
            min_edges = [(w2,u,v) for w2,u,v in edges if w2 == w and clusters[u] != clusters[v]]
            edges = [e for e in edges if e not in min_edges]
            
            NG.add_weighted_edges_from(min_edges)
            
            # merge clusters
            for _, u, v in min_edges:
                cluster_u = clusters[u]
                cluster_v = clusters[v]
                clusters = {n: cluster_u if c==cluster_v else c for n,c in clusters.items()}
        return NG
    
    NG = MST_pathfinder(G)
    
    # adjacency matrix
    adj = nx.to_numpy_array(NG)
    # binarize
    adj = (adj > 0).astype(int)
    return adj


# -------------------------
# main
# -------------------------

def main(domain, mode="metrics", fluency=None):
    """
    Main function for computing metrics or plotting fluency paths.
    
    Parameters
    ----------
    domain : str
        Domain name (folder in lexical_data)
    mode : str
        "metrics" or "plot"
    fluency : list of words or tuple of two lists
        Required if mode == "plot". For side-by-side plots, pass tuple: (high_coverage, low_coverage)
    
    Returns
    -------
    If mode=="metrics":
        stats_sem, stats_phon, stats_multiplex
    If mode=="plot":
        shows plots (no return)
    """
    import scipy.sparse as sp
    
    # --- load data ---
    S_sem  = pd.read_csv(f"data/lexical_data/{domain}/USE_semantic_matrix.csv",  header=None).values
    S_phon = pd.read_csv(f"data/lexical_data/{domain}/USE_phonological_matrix.csv", header=None).values
    logf   = pd.read_csv(f"data/lexical_data/{domain}/USE_frequencies.csv",  header=None)[1].values

    # --- restrict to empirically produced words ---
    S_sem, S_phon, logf, word_to_node = restrict_to_used_words(domain, S_sem, S_phon, logf)

    # --- convert similarity to distances ---
    D_sem = 1 - S_sem      # cosine similarity -> distance
    D_phon = 1- S_phon  # similarity -> distance

    # --- build PathFinder adjacency matrices ---
    A_sem = pathfinder_from_distance(D_sem)
    A_phon = pathfinder_from_distance(D_phon)

    # --- frequency weighting ---
    freq = normalize_freq(logf)
    W_sem = A_sem * (freq[:,None]**BETA) * (freq[None,:]**BETA)
    W_phon = A_phon * (freq[:,None]**BETA) * (freq[None,:]**BETA)

    # ensure symmetry
    W_sem = (W_sem + W_sem.T)/2
    W_phon = (W_phon + W_phon.T)/2

    # --- supra-adjacency for multiplex ---
    OMEGA_local = np.median(W_sem[W_sem>0])
    A_sup = supra_adjacency(sp.csr_matrix(W_sem), sp.csr_matrix(W_phon), OMEGA_local)

    # --- plotting mode ---
    if mode == "plot":
        if fluency is None:
            raise ValueError("fluency list must be provided for plot mode")

        coords_sem = embed_graph(W_sem)
        coords_phon = embed_graph(W_phon)
        # check if side-by-side (tuple) or single list
        if isinstance(fluency, tuple):
            high_coverage_fluency, low_coverage_fluency = fluency
            plot_two_fluency_side_by_side(coords_sem, W_sem,
                                          high_coverage_fluency, low_coverage_fluency,
                                          word_to_node)
        else: # single fluency list overlaid on both layers
            plot_network(coords_sem, W_sem, f"{domain} semantic network")
            #overlay_fluency(coords_sem, fluency, word_to_node)
            plot_multiplex_with_fluency(coords_sem, W_sem, coords_phon, W_phon, fluency, word_to_node)
            plt.show()
        return

    else:
        # --- metrics mode ---
        G_sem = ig.Graph.Weighted_Adjacency(W_sem.tolist(),
                                            mode="UNDIRECTED", attr="weight", loops=False)
        G_phon = ig.Graph.Weighted_Adjacency(W_phon.tolist(),
                                            mode="UNDIRECTED", attr="weight", loops=False)
        stats_sem = compute_graph_stats(G_sem)
        stats_phon = compute_graph_stats(G_phon)

        G_sup = ig.Graph.Weighted_Adjacency(A_sup.toarray().tolist(),
                                        mode="UNDIRECTED", attr="weight", loops=False)
        stats_multiplex = compute_graph_stats(G_sup)

        return stats_sem, stats_phon, stats_multiplex



if __name__ == "__main__":

    high_coverage_fluency = ["char",  "cat",  "dog",   "pig", "goat","horse", "fish", "bird" , "iguana",     "donkey",     "giraffe",    "tiger",      "lion",       "cheetah",    "jaguar",     "wolf" ,  "fox",        "lizard",     "guinea pig", "ostrich",    "octopus",    "dolphin"]
    low_coverage_fluency = ["cat", "dog", "rat",  "mouse","chipmunk","squirrel","lion","tiger","bobcat","monkey" , "gorilla" , "meerkat" , "hippo" ,"zebra", "donkey" ,"goat", "cat" , "horse", "bull" ,"moose" ,"deer" ,    "leopard"]
    # burning home ["people", "pets", "clothes","shoes", "hairbrush","bag" , "backpack", "purse" ,"wallet" ,"money" , "trophies" , "cards" ,"bracelet"]
    
    # animals ["elephant", "lion", "cat", "dog", "bird", "hyena", "bear", "polar bear", "black bear", "snake", "salamander"]
    

    #main("animals", mode="plot", fluency=(high_coverage_fluency, low_coverage_fluency))
    main("animals", mode = "metrics")

    # domains = ['animals', 'occupations', 'classroom', 'burning_home', 'excuses', 'beach']

    # all_stats = []

    # for domain in domains:
    #     print(f"Processing domain: {domain}")
    #     # call main() but modify it to return the stats instead of printing
    #     stats_sem, stats_phon, stats_multiplex = main(domain)

    #     # combine metrics into one flat dict per domain
    #     record = {"domain": domain}
    #     # prefix layer metrics
    #     record.update({f"sem_{k}": round(v,2) for k,v in stats_sem.items()})
    #     record.update({f"phon_{k}": round(v,2) for k,v in stats_phon.items()})
    #     record.update({f"multiplex_{k}": round(v,2) for k,v in stats_multiplex.items()})

    #     all_stats.append(record)

    # # convert to DataFrame
    # df = pd.DataFrame(all_stats).transpose().reset_index()
    # df.columns = df.iloc[0]

    # # show the table
    # print(df)
    # df.to_csv("network_metrics_summary.csv", index=False)

