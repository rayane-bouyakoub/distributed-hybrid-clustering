import csv
import numpy as np
import time
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

def load_csv(filename):
    data = []
    with open(filename, 'r') as file:
        reader = csv.reader(file)
        for row in reader:
            data.append([float(x) for x in row[:-1]])
    return np.array(data)

def calculate_distance(point1, point2):
    return np.sqrt(np.sum((point1 - point2) ** 2))

def assign_clusters(data, medoids):
    distances = np.array([[calculate_distance(point, medoid) for medoid in medoids] for point in data])
    return np.argmin(distances, axis=1)

def total_cost(data, medoids, assignments):
    return sum(calculate_distance(data[i], medoids[assignments[i]]) for i in range(len(data)))

def pam(data, k):
    n = data.shape[0]
    
    # Step 1: Choose K initial medoids randomly
    medoid_indices = np.random.choice(n, size=k, replace=False)
    medoids = data[medoid_indices]
    assignments = assign_clusters(data, medoids)
    current_cost = total_cost(data, medoids, assignments)
    
    while True:
        best_swap = None
        best_cost = current_cost

        # Prepare list of non-medoids
        non_medoid_indices = np.array([i for i in range(n) if i not in medoid_indices])
        
        # Step 2: Try all possible swaps
        for m_idx in range(k):
            for candidate_idx in non_medoid_indices:
                # Create new medoids by swapping
                new_medoids = medoids.copy()
                new_medoids[m_idx] = data[candidate_idx]
                
                # Calculate new assignments and cost
                new_assignments = assign_clusters(data, new_medoids)
                new_cost = total_cost(data, new_medoids, new_assignments)

                if new_cost < best_cost:
                    best_cost = new_cost
                    best_swap = (m_idx, candidate_idx, new_assignments)
        
        # Step 3: Perform best swap if found
        if best_swap:
            m_idx, candidate_idx, best_assignments = best_swap
            medoids[m_idx] = data[candidate_idx]
            medoid_indices[m_idx] = candidate_idx
            assignments = best_assignments
            current_cost = best_cost
        else:
            break  # No improvement → convergence

    return assignments, medoid_indices

def plot_clusters(data, assignments, medoid_indices, k):
    pca = PCA(n_components=2)
    reduced_data = pca.fit_transform(data)

    colors = ['red', 'blue', 'green', 'purple', 'orange', 'cyan', 'pink', 'brown']
    for cluster_idx in range(k):
        mask = (assignments == cluster_idx) & (~np.isin(np.arange(len(data)), medoid_indices))
        cluster_points = reduced_data[mask]
        plt.scatter(cluster_points[:, 0], cluster_points[:, 1],
                   color=colors[cluster_idx % len(colors)],
                   label=f"Cluster {cluster_idx + 1}", s=30)

    medoid_points = reduced_data[medoid_indices]
    plt.scatter(medoid_points[:, 0], medoid_points[:, 1],
               color='black', marker='+', s=200, label="Medoids")

    plt.title("K-Medoids Clustering with PCA (Medoids Highlighted)")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.legend()
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    data = load_csv("./datasets/seeds.csv")
    k = 3  # number of clusters
    
    start_time = time.time()
    assignments, medoids = pam(data, k)
    end_time = time.time()
    
    execution_time = end_time - start_time
    print(f"Execution time: {execution_time:.4f} seconds")
    print("Cluster assignments:", assignments)
    print("Medoid indices:", medoids)

    plot_clusters(data, assignments, medoids, k)