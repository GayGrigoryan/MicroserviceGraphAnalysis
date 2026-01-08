import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns

# =========================
# Define microservices
# =========================
microservices = ["Auth", "Billing", "Recommendation", "Logging"]

# =========================
# Adjacency matrix
# =========================
adj_matrix = np.array([
    [0, 1, 0, 0],
    [0, 0, 1, 0],
    [0, 0, 0, 1],
    [0, 0, 0, 0]
])

# =========================
# Part 1: Adjacency Matrix
# =========================
print("Adjacency Matrix:")
print(adj_matrix)

print("\nAdjacency Matrix with Labels:")
print("    ", "  ".join(microservices))
for i, row in enumerate(adj_matrix):
    print(f"{microservices[i]:<13}", row)

# =========================
# Part 2: Degree Analysis
# =========================
out_degree = adj_matrix.sum(axis=1)
in_degree = adj_matrix.sum(axis=0)

print("\nOut-degree of each service:")
for name, degree in zip(microservices, out_degree):
    print(f"{name}: {degree}")

print("\nIn-degree of each service:")
for name, degree in zip(microservices, in_degree):
    print(f"{name}: {degree}")

# =========================
# Part 3: Path Analysis
# =========================
paths_length_2 = np.linalg.matrix_power(adj_matrix, 2)
paths_length_3 = np.linalg.matrix_power(adj_matrix, 3)

print("\nPaths of length 2 (A^2):")
print(paths_length_2)

print("\nPaths of length 3 (A^3):")
print(paths_length_3)

# =========================
# Part 4: Eigenvalue Analysis
# =========================
eigenvalues = np.linalg.eigvals(adj_matrix)
largest_eigenvalue = max(eigenvalues)

print("\nEigenvalues of the adjacency matrix:")
print(eigenvalues)

print("\nLargest eigenvalue:", largest_eigenvalue)

# =========================
# Part 5: Visualizations
# =========================

# Directed graph
G = nx.DiGraph(adj_matrix)
G = nx.relabel_nodes(G, dict(enumerate(microservices)))

plt.figure(figsize=(6,4))
pos = nx.spring_layout(G)
nx.draw(G, pos, with_labels=True, node_color='lightblue', arrowsize=20, node_size=2000)
plt.title("Microservice Communication Graph")
plt.show()

# Heatmap
plt.figure(figsize=(6,4))
sns.heatmap(adj_matrix, annot=True, fmt="d", xticklabels=microservices, yticklabels=microservices, cmap="Blues")
plt.title("Adjacency Matrix Heatmap")
plt.show()
