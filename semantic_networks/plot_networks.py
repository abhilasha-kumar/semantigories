import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import os
import numpy as np

def plot_network(G, category, layout_types, output_dir):
    # Use spring layout for visualization
    for layout_type in layout_types:
        # check if layout_type is in the output_dir
        if os.path.exists(os.path.join(output_dir, f"{category}_{layout_type}_network.png")):
            print(f"Layout {layout_type} already exists for {category}")
            continue
        if layout_type == "spring":
            pos = nx.spring_layout(G, seed=42)
        elif layout_type == "kamada_kawai":
            pos = nx.kamada_kawai_layout(G)
        elif layout_type == "shell":
            pos = nx.shell_layout(G)
        elif layout_type == "spectral":
            pos = nx.spectral_layout(G)
        else:
            print(f"Invalid layout type: {layout_type}")
            continue
        print(f"Plotting {layout_type} layout...")
        plt.figure(figsize=(8, 8))
        nx.draw_networkx_nodes(G, pos, node_size=30, node_color="skyblue", alpha=0.8)
        nx.draw_networkx_edges(G, pos, width=0.5, alpha=0.5)
        plt.title(f"Network: {category}", fontsize=16)
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"{category}_{layout_type}_network.png"), dpi=300)
        plt.close()

def plot_fluency_on_network(G, fluency, pos=None, output_path=None, figsize=(12, 12), edgecolor = "red"):
    """
    Plots a single fluency trajectory on the full semantic network,
    with consistent layout for comparing multiple fluency lists.

    Parameters
    ----------
    G : networkx.Graph
        Semantic network
    fluency : list of str
        Ordered word sequence from one participant
    pos : dict, optional
        Precomputed layout positions (nx.kamada_kawai_layout recommended)
    output_path : str, optional
        Path to save the figure
    figsize : tuple, optional
        Figure size
    """
    import numpy as np
    import matplotlib.pyplot as plt

    if pos is None:
        # Compute layout once if not provided
        pos = nx.kamada_kawai_layout(G)

    fig, ax = plt.subplots(figsize=figsize)

    # Keep only nodes in the graph
    path_nodes = [w for w in fluency if w in G.nodes()]
    if len(path_nodes) < 1:
        print("No valid nodes in the network for this fluency list.")
        return

    # Sort nodes and edges for deterministic plotting
    nodes_sorted = sorted(G.nodes())
    edges_sorted = sorted(G.edges())

    # --- Draw edges ---
    for u, v in edges_sorted:
        if u in path_nodes or v in path_nodes:
            lw, alpha = 0.8, 0.3
        else:
            lw, alpha = 0.01, 0.01
        ax.plot([pos[u][0], pos[v][0]], [pos[u][1], pos[v][1]],
                c=edgecolor, lw=lw, alpha=alpha, zorder=0)

    # --- Draw nodes ---
    for n in nodes_sorted:
        if n in path_nodes:
            ax.scatter(pos[n][0], pos[n][1], s=10, c='purple', zorder=2)
        else:
            ax.scatter(pos[n][0], pos[n][1], s=10, c='black', alpha=0.01, zorder=1)

    # --- Draw trajectory arrows ---
    xy = np.array([pos[n] for n in path_nodes])
    for i in range(len(xy) - 1):
        ax.annotate("",
                    xy=xy[i+1], xytext=xy[i],
                    arrowprops=dict(arrowstyle="->",
                                    color="#777777",
                                    lw=0.7,
                                    connectionstyle="arc3,rad=0.2",
                                    shrinkA=0, shrinkB=0),
                    zorder=1)

    # --- Highlight start and end nodes ---
    ax.scatter(xy[0,0], xy[0,1], s=15, c='red', zorder=3, )
    ax.scatter(xy[-1,0], xy[-1,1], s=15, c='blue', zorder=3)

    # --- Label words with consistent offset ---
    offset = 0.030  # adjust based on network density
    for (x, y), word in zip(xy, path_nodes):
        ax.text(x + offset, y + offset, word, fontsize=10, zorder=4)

    ax.axis("off")
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=300)
    plt.show()


### MAIN SCRIPT ###

output_dir = "network_plots"
os.makedirs(output_dir, exist_ok=True)

categories_info = {
    # "animals": {
    #     # Subject fa19e39c-6371-4780-8cd8-cf00d2f2344d
    #     "high_fluency" : ["dog" , "cat" , "tiger" , "lion" , "seal" , "seagull" , "bluebird" , "cardinal" , "butterfly" , "lizard" , "axolotl" , "kangaroo" , "koala" , "sloth" , "jaguar" , "clouded leopard" , "mountain lion" , "jellyfish" , "sperm whale" , "orca" , "blue whale" , "dolphin" , "elk" , "zebra"],
    #     # Subject d7271209-f3b4-425e-b7fe-fbb30f8d1a7a
    #     "low_fluency"  : ["dog" ,    "cat" ,    "sheep" ,  "lion" ,   "cat" ,    "bull",    "buffalo", "dog"  ,   "hen" ,    "goose",  "bird"],
    #     "edgecolor": "#009392"
    # },
    # "occupations": {
    #     # Subject d3fdf8fd-b0d0-4178-b138-4079132a9815
    #     "high_fluency": ["doctor","lawyer","ride operator","phone operator","nurse","chemist" , "receptionist", "teacher" , "director" , "ceo" ,"retail associate", "cashier" ,"waitress" , "clerk" , "librarian" ,"barista","truck driver", "post office worker", "delivery driver", "doordasher"],
    #     # Subject 6b44685e-8bd0-4d07-a0ee-d2876ca159e7
    #     "low_fluency": ["doctor","accountant", "plumber","nurse" , "pilot", "teacher","engineer","chef","doctor"],
    #     "edgecolor": "#39B185"
    # },
    # "beach": {
    #     # Subject 6644f254-7427-4206-b61a-69b59140e355
    #     "high_fluency": ["sand", "turtle", "waves", "water", "rocks", "shovel", "towel", "seagull", "shorts", "surfboard", "paddles", "snorkel", "whale", "dolphin", "clouds", "swimmer", "cooler", "drink", "car", "car", "speaker", "tank top"],
    #     # Subject a400e8ca-4782-4e9e-8b50-54ef9ecc83aa
    #     "low_fluency": ["sand", "stone", "fish", "sharks", "shells", "seaweed", "sand", "water", "diver", "boat"],
    #     "edgecolor": "#9CCB86"
    # },
    # "classroom": {
    #     # Subject a60fea92-40eb-4acd-ad8f-6d84c610017a
    #     "high_fluency": ["desk", "pencil", "eraser", "paper", "lights", "student", "teacher", "apple", "chalk", "chalkboard", "crayons", "colored pencils", "glue", "stapler", "staples", "pencil sharpener", "mechanical pencil", "gum", "drawings", "flag", "ruler", "globe", "poster", "test", "book", "clock"],
    #     # Subject 3376d372-1ed9-4700-a2db-f72a21421bea
    #     "low_fluency": ["desk", "chair", "chalk", "marker", "notebook", "pencil", "desk", "clock"],
    #     "edgecolor": "#E9E29C"
    # },
    # "burning_home": {
    #     # Subject add1c4f9-8c89-4b78-ba95-2e84a8dd1fa4
    #     "high_fluency": ["pets", "children", "family photos", "important documents", "wallet", "keys", "phone", "laptop", "irreplaceable heirlooms", "jewelry", "medication", "external hard drive", "passport", "birth certificate", "marriage license", "financial records", "sentimental artwork", "small safe", "emergency cash", "glasses", "contact lenses"],
    #     # Subject 73ae4276-48c8-495b-b588-9539a698975f
    #     "low_fluency": ["pets", "kids", "family", "wallet", "phone"],
    #     "edgecolor": "#EEB479"
    # },
    "excuses": {
        # Subject 91f68ea9-3d6c-4b81-b75f-b61661ff4b7d
        "high_fluency": ["traffic", "sick", "helping someone", "woke up late", "alarm fail", "accident", "crash", "fire", "forgot", "doing something else", "was not told", "went to wrong place", "forgot alarm", "preoccupied", "blew it off", "dont care"],
        # Subject ab83b707-3621-4977-ba4b-b6e272da0ed8
        "low_fluency": ["traffic", "oversleeping", "weather", "car breakdown", "public transport", "traffic accident"],
        "edgecolor": "#E88471"
    }
}

for category, info in categories_info.items():
    csv_path = f"estimated_networks/{category}.csv"
    if not os.path.exists(csv_path):
        continue
    df = pd.read_csv(csv_path, index_col=0)
    G = nx.from_pandas_adjacency(df)

    pos = nx.kamada_kawai_layout(G)

    # Plot high fluency
    plot_fluency_on_network(
        G, info['high_fluency'], pos=pos,
        output_path=f"network_plots/{category}_high.png",
        figsize=(12,12),
        edgecolor=info['edgecolor']
    )

    # Plot low fluency
    plot_fluency_on_network(
        G, info['low_fluency'], pos=pos,
        output_path=f"network_plots/{category}_low.png",
        figsize=(12,12),
        edgecolor=info['edgecolor']
    )


# for category in categories:
#     csv_path = f"estimated_networks/{category}.csv"
#     if not os.path.exists(csv_path):
#         print(f"File not found for {category}: {csv_path}")
#         continue

#     print(f"Loading network for {category}...")
#     df = pd.read_csv(csv_path, index_col=0)
#     G = nx.from_pandas_adjacency(df)
    
#     # Example fluency lists
    

#     pos = nx.kamada_kawai_layout(G)

#     # Then plot different fluency lists using the same pos
#     plot_fluency_on_network(G, fluency_high, pos=pos,output_path="network_plots/animals_high_fluency.png")
#     plot_fluency_on_network(G, fluency_low, pos=pos,output_path="network_plots/animals_low_fluency.png")
