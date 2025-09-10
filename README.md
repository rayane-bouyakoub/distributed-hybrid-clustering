# Distributed Hybrid Clustering

A distributed implementation that combines the speed of K-means with the robustness of K-medoids clustering algorithms to achieve optimal performance in unsupervised learning tasks.

---

## 🎯 Project Overview

This project addresses the limitations of traditional clustering algorithms by creating a hybrid distributed approach:

- **K-means:** Fast but sensitive to outliers and noise  
- **K-medoids:** Robust to outliers but computationally expensive  
- **Our Solution:** Distributed hybrid algorithm leveraging the strengths of both  

---

## 🔬 Problem Statement

Traditional clustering algorithms face a trade-off between **speed** and **quality**:

- **K-means** provides quick results but poor performance with noisy data  
- **K-medoids** delivers high-quality clustering but requires extensive computation time  

This project implements a **distributed resolution approach** to combine these complementary algorithms effectively.  

---

## ✨ Features

- **Hybrid Algorithm:** Combines K-means efficiency with K-medoids robustness  
- **Distributed Processing:** Leverages parallel computing for scalability  
- **Quality Optimization:** Maintains high clustering quality while reducing computation time  
- **Scalable Design:** Suitable for large datasets through distributed architecture  

---

## 🏗️ Algorithm Design

### Input
- `K`: Number of clusters  
- `D`: Dataset containing `N` objects  

### Output
- Set of **K high-quality clusters**  

### Method
1. **Initial Phase:** Distribute data across processing nodes  
2. **Local Clustering:** Apply **K-means** for initial rapid clustering  
3. **Quality Enhancement:** Use **K-medoids** to refine cluster centers  
4. **Distributed Coordination:** Synchronize results across nodes  
5. **Convergence:** Iterate until optimal clustering is achieved  