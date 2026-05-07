import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import sys

categories = ["animals", "beach", "burning_home", "classroom","excuses","occupations"]

network_stat_data = []
for category in categories:
    if category == "animals":
        category_type = "taxonomic"
    elif category == "beach":
        category_type = "thematic"
    elif category == "burning_home":
        category_type = "ad hoc"
    elif category == "classroom":
        category_type = "thematic"
    elif category == "excuses":
        category_type = "ad hoc"
    elif category == "occupations":
        category_type = "taxonomic"
    print(f"Calculating statistics for {category}")
    try:
        graph = pd.read_csv(f'estimated_networks_final/{category}.csv', index_col=0)
    except:
        print(f"No network found for {category}")
        continue
    graph = nx.from_pandas_adjacency(graph)

    # Check if the graph is fully connected
    fully_connected = nx.is_connected(graph)
    print(fully_connected)
    # If the graph is not fully connected, get the largest connected component
    if not nx.is_connected(graph):
        graph_0 = max(nx.connected_components(graph), key=len)
        graph = nx.subgraph(graph, graph_0)
    

    # Calculate modularity
    print("Calculating modularity...")
    modularity = nx.community.modularity(graph, nx.community.louvain_communities(graph))
    print(modularity)

    # Calculate clustering coefficient
    print("Calculating clustering coefficient...")
    clustering_coefficient = nx.average_clustering(graph)
    print(clustering_coefficient)

    # Calculate average shortest path length    
    print("Calculating average shortest path length...")
    average_shortest_path_length = nx.average_shortest_path_length(graph)
    print(average_shortest_path_length)

    # Calculate diameter
    print("Calculating diameter...")
    diameter = nx.diameter(graph)
    print(diameter) 

    # Calculate density
    print("Calculating density...")
    density = nx.density(graph)
    print(density)  

    # Calculate average degree
    print("Calculating average degree...")
    average_degree = sum(dict(graph.degree()).values()) / len(graph)
    print(average_degree)   

    # Calculate average clustering coefficient
    print("Calculating average clustering coefficient...")
    average_clustering_coefficient = nx.average_clustering(graph)
    print(average_clustering_coefficient)   

    # Calculate average degree
    print("Calculating average degree...")
    average_degree = sum(dict(graph.degree()).values()) / len(graph)
    print(average_degree)

    network_stat_dict = {
        "category": category,
        "fully_connected": fully_connected,
        "modularity": modularity,
        "clustering_coefficient": clustering_coefficient,
        "average_shortest_path_length": average_shortest_path_length,
        "diameter": diameter,
        "density": density,
        "average_degree": average_degree,
        "average_clustering_coefficient": average_clustering_coefficient,
        "num_nodes": len(graph),
        "num_edges": len(graph.edges()),
        "category_type": category_type
        # "small_world_coefficient": small_world_coefficient,
        # "rich_club_coefficient": rich_club_coefficient
    }
    
    network_stat_data.append(network_stat_dict)

network_stat_data = pd.DataFrame(network_stat_data)
network_stat_data.to_csv("network_statistics.csv", index=False)
