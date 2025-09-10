import csv
import random
import math
import time
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# Read data from CSV file
def load_csv(filename):
    data = []
    with open(filename, 'r') as file:
        reader = csv.reader(file)
        for row in reader:
            data.append([float(x) for x in row[:-1]])
    return data

# Euclidean distance between two points
def euclidean(p1, p2):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(p1, p2)))

# Assign each point to the nearest centroid
def assign_clusters(data, centroids):
    clusters = [[] for _ in centroids]
    assignments = []
    for point in data:
        distances = [euclidean(point, centroid) for centroid in centroids]
        min_index = distances.index(min(distances))
        clusters[min_index].append(point)
        assignments.append(min_index)
    return assignments, clusters

# Compute new centroids from the clusters
def compute_centroids(clusters):
    centroids = []
    for cluster in clusters:
        if cluster:
            centroid = [sum(dim) / len(cluster) for dim in zip(*cluster)]
        else:
            centroid = [0.0] * len(clusters[0][0])  # Avoid crash if cluster is empty
        centroids.append(centroid)
    return centroids

# K-Means algorithm
def kmeans(data, k):
    # Initialize centroids randomly
    centroids = random.sample(data, k)
    assignments = None
    
    while True:
        new_assignments, clusters = assign_clusters(data, centroids)
        
        if new_assignments == assignments:
            break  # Converged
        
        assignments = new_assignments

        centroids = compute_centroids(clusters)
    
    return centroids, assignments, clusters

def plot_clusters(data, assignments, centroids, k):
    # Reduce data to 2D with PCA
    pca = PCA(n_components=2)
    reduced_data = pca.fit_transform(data)
    reduced_centroids = pca.transform(centroids)  # <== transform centroids too

    # Plot points
    colors = ['red', 'blue', 'green', 'purple', 'orange', 'cyan', 'pink', 'brown']
    for cluster_idx in range(k):
        cluster_points = [reduced_data[i] for i in range(len(data)) if assignments[i] == cluster_idx]
        xs = [point[0] for point in cluster_points]
        ys = [point[1] for point in cluster_points]
        plt.scatter(xs, ys, color=colors[cluster_idx % len(colors)], label=f"Cluster {cluster_idx + 1}")

    # Plot centroids
    centroid_xs = [point[0] for point in reduced_centroids]
    centroid_ys = [point[1] for point in reduced_centroids]
    plt.scatter(centroid_xs, centroid_ys, marker='+', s=200, c='black', label="Centroids")

    plt.title("K-Means Clustering with PCA")
    plt.xlabel("Principal Component 1")
    plt.ylabel("Principal Component 2")
    plt.legend()
    plt.grid(True)
    plt.show()

# Example usage
if __name__ == "__main__":
    data = load_csv("./datasets/seeds.csv")
    k = 3  # number of clusters
    
    start_time = time.time()

    centroids, assignments, clusters = kmeans(data, k)

    end_time = time.time()
    
    execution_time = end_time - start_time
    print(f"Execution time: {execution_time:.4f} seconds")

    print(centroids)

    print(assignments)
    
    for i, cluster in enumerate(clusters):
        print(f"Cluster {i+1} ({len(cluster)} points):")
        for point in cluster:
            print(point)
        print()

    # Plot the results
    plot_clusters(data, assignments, centroids, k)