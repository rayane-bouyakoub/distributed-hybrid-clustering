import csv
import random
import math
import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import time
from scipy.spatial.distance import cdist

def load_csv(filename):
    """Load data from CSV file and convert to numpy array"""
    data = []
    with open(filename, 'r') as file:
        reader = csv.reader(file)
        for row in reader:
            data.append([float(x) for x in row[:-1]])  # Exclude the last column (label)
    return np.array(data)

def assign_clusters(data, centroids):
    """Vectorized cluster assignment"""
    distances = cdist(data, centroids, 'euclidean')
    assignments = np.argmin(distances, axis=1)
    clusters = [data[assignments == i] for i in range(len(centroids))]
    return assignments, clusters

def compute_centroids(clusters):
    """Vectorized centroid computation"""
    return [np.mean(cluster, axis=0) for cluster in clusters if len(cluster) > 0]

def initialize_centroids_random(data, k):
    """Randomly initialize centroids"""
    indices = random.sample(range(len(data)), k)
    return data[indices]


def process_kmeans_subset(data_subset, k, all_data):
    centroids = initialize_centroids_random(data_subset, k)
    assignments = None

    while True: 
        new_assignments, clusters = assign_clusters(data_subset, centroids)
        if assignments is not None and np.all(new_assignments == assignments):
            break
        assignments = new_assignments
        centroids = compute_centroids(clusters)
    
    # Calculate cost efficiently
    all_dists = cdist(all_data, centroids, 'euclidean')
    # Get assignments for all data points, not just the subset
    all_assignments = np.argmin(all_dists, axis=1)
    total_cost = sum(all_dists[i, all_assignments[i]] for i in range(len(all_data)))
    
    return centroids, total_cost

def distributed_kmeans(data, k, num_threads):
    """Distributed KMeans using process_kmeans_subset"""
    # Split data into subsets for parallel processing
    data_subsets = np.array_split(data, num_threads)
    
    # Setup parallel processing
    results = []
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        futures = [executor.submit(process_kmeans_subset, subset, k, data) for subset in data_subsets]
        results = [future.result() for future in futures]
    
    # Find the best result based on cost
    best_centroids, min_cost = min(results, key=lambda x: x[1])
    
    # Assign final clusters
    final_assignments = np.argmin(cdist(data, best_centroids, 'euclidean'), axis=1)
    
    return best_centroids, final_assignments, min_cost

def find_medoids(data, centroids, assignments, num_threads):
    """Parallel medoid finding"""
    medoids = []
    medoid_indices = []
    
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        futures = []
        for i in range(len(centroids)):
            cluster_data = data[assignments == i]
            futures.append(executor.submit(
                lambda c, d: d[np.argmin(cdist(d, [c], 'euclidean'))] if len(d) > 0 else c,
                centroids[i], cluster_data
            ))
        
        for i, future in enumerate(futures):
            medoid = future.result()
            medoids.append(medoid)
            # Find index in original data
            idx = np.where((data == medoid).all(axis=1))[0]
            medoid_indices.append(idx[0] if len(idx) > 0 else -1)
    
    return medoids, medoid_indices

def evaluate_swap(data, medoids, assignments, m_idx, candidate_idx, current_cost):
    """Evaluate a potential medoid swap"""
    # Create new medoids with the candidate swap
    new_medoids = np.array(medoids.copy())
    new_medoids[m_idx] = data[candidate_idx]
    
    # Calculate distances and reassign points to closest medoids
    distances = cdist(data, new_medoids, 'euclidean')
    new_assignments = np.argmin(distances, axis=1)
    
    # Calculate cost efficiently using vectorized operations
    indices = np.arange(len(data))
    new_cost = distances[indices, new_assignments].sum()
    
    if new_cost < current_cost:
        # Update medoid indices
        new_medoid_indices = []
        for med in new_medoids:
            idx = np.where((data == med).all(axis=1))[0]
            new_medoid_indices.append(idx[0] if len(idx) > 0 else -1)
        return (new_medoids, new_medoid_indices, new_assignments, new_cost)
    return None

def distributed_pam(data, medoids, medoid_indices, assignments, num_threads):
    """Optimized distributed PAM algorithm"""
    current_cost = np.min(cdist(data, medoids, 'euclidean'), axis=1).sum()
    improved = True
    
    while improved:
        improved = False
        
        # Evaluate swaps in parallel
        with ThreadPoolExecutor(max_workers=num_threads) as executor:
            futures = []
            non_medoids = [i for i in range(len(data)) if i not in medoid_indices]
            sample_size = min(500, len(non_medoids))  # Limit number of swaps evaluated
            
            for m_idx in range(len(medoids)):
                candidates = np.random.choice(non_medoids, size=sample_size, replace=False)
                for candidate in candidates:
                    futures.append(executor.submit(
                        evaluate_swap, data, medoids, assignments, m_idx, candidate, current_cost
                    ))
            
            # Process results
            for future in futures:
                result = future.result()
                if result and result[3] < current_cost:
                    current_cost = result[3]
                    medoids, medoid_indices, assignments = result[:3]
                    improved = True
        
        if not improved:
            break
    
    return medoids, medoid_indices, assignments

def hybrid_kmeans_kmedoids(data, k, num_threads=4):
    """Optimized hybrid KMeans-KMedoids algorithm"""
    start_time = time.time()
    
    # Step 1: Faster KMeans initialization
    print("Running optimized KMeans initialization...")
    centroids, assignments, _ = distributed_kmeans(data, k, num_threads)
    kmeans_time = time.time() - start_time
    print(f"KMeans completed in {kmeans_time:.2f} seconds")
    
    # Step 2: Find medoids more efficiently
    print("Finding medoids...")
    start_time = time.time()
    medoids, medoid_indices = find_medoids(data, centroids, assignments, num_threads)
    find_medoids_time = time.time() - start_time
    print(f"Found medoids in {find_medoids_time:.2f} seconds")
    
    # Step 3: Optimized PAM
    print("Running optimized PAM...")
    start_time = time.time()
    final_medoids, final_medoid_indices, final_assignments = distributed_pam(
        data, medoids, medoid_indices, assignments, num_threads
    )
    pam_time = time.time() - start_time
    print(f"PAM completed in {pam_time:.2f} seconds")
    
    total_time = time.time() - start_time
    print(f"Total execution time: {total_time:.2f} seconds")
    
    return final_medoids, final_medoid_indices, final_assignments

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
    # Load data
    data = load_csv("./datasets/cleaned_covtype.csv")
    k = 3  # number of clusters
    num_threads = 8
    
    print(f"Clustering {len(data)} points into {k} clusters using {num_threads} threads")
    
    # Run the optimized hybrid algorithm
    medoids, medoid_indices, assignments = hybrid_kmeans_kmedoids(data, k, num_threads)
    
    # Print results
    print(f"Final medoid indices: {medoid_indices}")
    
    # Plot the results
    plot_clusters(data, assignments, medoid_indices, k)