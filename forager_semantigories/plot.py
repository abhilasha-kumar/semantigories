import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

# Example data: replace these with actual fluency lists
# Participant 1
data1 = pd.DataFrame({
    'Fluency_Item': ['dog','cat','deer','lion','tiger','bear','racoon'],
    'Semantic_Similarity': [0.0001,0.624,0.354,0.411,0.529,0.451,0.284],
    'Frequency': [5.1,4.78,4.12,4.25,4.3,4.71,2.24]
})

# Participant 2
data2 = pd.DataFrame({
    'Fluency_Item': ['cat','dog','bunny','lizard','giraffe','ox','goat','pig','cow','chicken','duck','porcupine','penguin','hippo','elephant','deer','lobster'],
    'Semantic_Similarity': [0.0001,0.624,0.489,0.367,0.313,0.281,0.248,0.478,0.507,0.484,0.483,0.275,0.293,0.4,0.545,0.457,0.342],
    'Frequency': [4.78,5.1,3.88,3.63,3.32,3.47,4.02,4.14,4.14,4.63,4.21,2.88,3.78,3.13,4.08,4.12,3.65]
})

def plot_fluency_path(data, participant_id, beta_sem_local, alpha, p):
    items = data['Fluency_Item'].values
    sem = data['Semantic_Similarity'].values
    freq = data['Frequency'].values
    
    plt.figure(figsize=(12,6))
    plt.title(f'Participant {participant_id} Semantic Search Path\nBeta_sem_local={beta_sem_local}, alpha={alpha}, p={p}')
    
    # Scatter points
    plt.scatter(range(len(items)), sem, s=100, c='skyblue', label='Items')
    
    # Connect with lines and indicate local/global jumps
    for i in range(1, len(items)):
        dist = abs(sem[i] - sem[i-1])
        lw = 1 + 5*(1 - dist)  # thicker lines for short/local jumps
        color = 'green' if dist < 0.3 else 'red'  # local vs global jump
        plt.plot([i-1, i], [sem[i-1], sem[i]], lw=lw, color=color)
    
    # Annotate items
    for i, item in enumerate(items):
        plt.text(i, sem[i]+0.02, item, rotation=45, ha='right')
    
    plt.xlabel('Recall order')
    plt.ylabel('Semantic similarity')
    plt.ylim(0,1)
    plt.legend(['Local jump','Global jump','Item'])
    plt.show()

# Plot both participants
plot_fluency_path(data1, participant_id=1, beta_sem_local=3.9, alpha=5.0, p=0.252)
plot_fluency_path(data2, participant_id=2, beta_sem_local=6.72, alpha=1.08, p=0.375)
