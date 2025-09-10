import sys
import os
import time
import csv
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
                            QTableView, QPushButton, QFileDialog, QLabel, QComboBox, 
                            QSpinBox, QGroupBox, QGridLayout, QTabWidget, QMessageBox,
                            QScrollArea, QSplitter, QFrame)
from PyQt5.QtCore import Qt, QAbstractTableModel, QSize
from PyQt5.QtGui import QColor, QPalette, QFont
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

# Import your existing clustering algorithms
from kmeans import kmeans, load_csv as kmeans_load
from pam_numpy import pam, load_csv as pam_load
from distributed_hybrid import hybrid_kmeans_kmedoids, load_csv as hybrid_load

class PandasModel(QAbstractTableModel):
    """Model for displaying pandas DataFrame in a QTableView"""
    def __init__(self, data):
        super().__init__()
        self._data = data

    def rowCount(self, parent=None):
        return self._data.shape[0]

    def columnCount(self, parent=None):
        return self._data.shape[1]

    def data(self, index, role=Qt.DisplayRole):
        if index.isValid():
            if role == Qt.DisplayRole:
                return str(self._data.iloc[index.row(), index.column()])
            if role == Qt.BackgroundRole:
                # Color rows based on cluster if cluster column exists
                if 'Cluster' in self._data.columns and index.column() == self._data.columns.get_loc('Cluster'):
                    cluster_idx = self._data.iloc[index.row(), index.column()]
                    colors = ['#FFB3BA', '#BAFFC9', '#BAE1FF', '#FFFFBA', '#E0BBE4', '#FFDAC1', '#C7CEEA', '#B5EAD7']
                    return QColor(colors[int(cluster_idx) % len(colors)])
        return None

    def headerData(self, section, orientation, role):
        if role == Qt.DisplayRole:
            if orientation == Qt.Horizontal:
                return str(self._data.columns[section])
            if orientation == Qt.Vertical:
                return str(self._data.index[section])
        return None


class MatplotlibCanvas(FigureCanvas):
    """Canvas for Matplotlib plots"""
    def __init__(self, parent=None, width=8, height=6, dpi=100):
        self.fig = Figure(figsize=(width, height), dpi=dpi, tight_layout=True)
        self.axes = self.fig.add_subplot(111)
        super().__init__(self.fig)


class ClusteringApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.title = "Clustering Application"
        self.data = None
        self.df = None
        self.initUI()
        
    def initUI(self):
        self.setWindowTitle(self.title)
        self.setGeometry(100, 100, 1200, 800)
        
        # Set application style
        self.setStyleSheet("""
            QMainWindow {
                background-color: #F0F0F5;
            }
            QLabel {
                font-size: 12px;
                color: #333;
            }
            QGroupBox {
                font-size: 13px;
                font-weight: bold;
                border: 1px solid #C0C0C0;
                border-radius: 5px;
                margin-top: 10px;
                background-color: #FFFFFF;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
            }
            QPushButton {
                background-color: #4C72B0;
                color: white;
                border-radius: 4px;
                padding: 6px 12px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #375A9B;
            }
            QPushButton:pressed {
                background-color: #2E4C82;
            }
            QComboBox, QSpinBox {
                border: 1px solid #C0C0C0;
                border-radius: 3px;
                padding: 3px;
            }
            QTableView {
                border: 1px solid #C0C0C0;
                gridline-color: #E0E0E0;
                background-color: white;
            }
            QHeaderView::section {
                background-color: #E0E0E0;
                padding: 4px;
                border: 1px solid #C0C0C0;
                font-weight: bold;
            }
        """)
        
        # Create the central widget and main layout
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        
        # Create top control panel
        control_panel = QGroupBox("Control Panel")
        control_layout = QGridLayout()
        control_panel.setLayout(control_layout)
        
        # File selection
        self.file_label = QLabel("Dataset:")
        self.file_path_label = QLabel("No file selected")
        self.file_path_label.setStyleSheet("color: #888;")
        self.import_btn = QPushButton("Import CSV")
        self.import_btn.clicked.connect(self.import_file)
        
        # Clustering method selection
        method_label = QLabel("Clustering Method:")
        self.method_combo = QComboBox()
        self.method_combo.addItems(["K-Means", "PAM (K-Medoids)", "Hybrid + Distributed"])
        self.method_combo.currentIndexChanged.connect(self.update_control_visibility)
        
        # K selection
        k_label = QLabel("Number of Clusters (K):")
        self.k_spinbox = QSpinBox()
        self.k_spinbox.setRange(2, 10)
        self.k_spinbox.setValue(3)
        
        # Threads selection (for hybrid)
        threads_label = QLabel("Number of Nodes:")
        self.threads_spinbox = QSpinBox()
        self.threads_spinbox.setRange(1, 16)
        self.threads_spinbox.setValue(4)
        
        # Action buttons
        self.run_btn = QPushButton("Run Clustering")
        self.run_btn.clicked.connect(self.run_clustering)
        self.run_btn.setEnabled(False)
        
        self.clear_btn = QPushButton("Clear")
        self.clear_btn.clicked.connect(self.clear_all)
        
        # Add controls to grid
        control_layout.addWidget(self.file_label, 0, 0)
        control_layout.addWidget(self.file_path_label, 0, 1)
        control_layout.addWidget(self.import_btn, 0, 2)
        control_layout.addWidget(method_label, 1, 0)
        control_layout.addWidget(self.method_combo, 1, 1)
        control_layout.addWidget(k_label, 2, 0)
        control_layout.addWidget(self.k_spinbox, 2, 1)
        control_layout.addWidget(threads_label, 3, 0)
        control_layout.addWidget(self.threads_spinbox, 3, 1)
        control_layout.addWidget(self.run_btn, 4, 0)
        control_layout.addWidget(self.clear_btn, 4, 1)
        
        # Create splitter for results area
        results_splitter = QSplitter(Qt.Horizontal)
        
        # Create data view panel
        data_panel = QGroupBox("Dataset View")
        data_layout = QVBoxLayout()
        self.table_view = QTableView()
        self.table_view.setAlternatingRowColors(True)
        data_layout.addWidget(self.table_view)
        data_panel.setLayout(data_layout)
        
        # Create results tab widget
        results_tabs = QTabWidget()
        
        # Visualization tab
        viz_tab = QWidget()
        viz_layout = QVBoxLayout()
        self.plot_canvas = MatplotlibCanvas(width=5, height=4)
        viz_layout.addWidget(self.plot_canvas)
        viz_tab.setLayout(viz_layout)
        
        # Metrics tab
        metrics_tab = QWidget()
        metrics_layout = QVBoxLayout()
        
        self.metrics_group = QGroupBox("Performance Metrics")
        metrics_grid = QGridLayout()
        metrics_grid.setVerticalSpacing(30)
        metrics_grid.setContentsMargins(10, 30, 10, 10)
        
        # Metric labels
        self.execution_time_label = QLabel("Execution Time: N/A")
        self.silhouette_label = QLabel("Silhouette Score: N/A")
        self.inertia_label = QLabel("Intra-cluster Inertia: N/A")
        self.intercluster_label = QLabel("Inter-cluster Distance: N/A")

        # Make metric labels more visually distinct
        font = QFont()
        font.setPointSize(12)
        self.execution_time_label.setFont(font)
        self.silhouette_label.setFont(font)
        self.inertia_label.setFont(font)
        self.intercluster_label.setFont(font)
        
        metrics_grid.addWidget(self.execution_time_label, 0, 0)
        metrics_grid.addWidget(self.silhouette_label, 1, 0)
        metrics_grid.addWidget(self.inertia_label, 2, 0)
        metrics_grid.addWidget(self.intercluster_label, 3, 0)
        
        self.metrics_group.setLayout(metrics_grid)
        metrics_layout.addWidget(self.metrics_group)
        metrics_layout.addStretch()
        metrics_tab.setLayout(metrics_layout)
        
        # Add tabs
        results_tabs.addTab(viz_tab, "Visualization")
        results_tabs.addTab(metrics_tab, "Metrics")
        
        # Add panels to splitter
        results_splitter.addWidget(data_panel)
        results_splitter.addWidget(results_tabs)
        results_splitter.setSizes([400, 800])
        
        # Add to main layout
        main_layout.addWidget(control_panel)
        main_layout.addWidget(results_splitter, 1)
        
        # Status bar
        self.statusBar().showMessage("")
        
        # Initial UI update
        self.update_control_visibility()
        
    def update_control_visibility(self):
        # Show threads option only for hybrid method
        is_hybrid = self.method_combo.currentText() == "Hybrid + Distributed"
        self.threads_spinbox.setEnabled(is_hybrid)
        
    def import_file(self):
        options = QFileDialog.Options()
        file_path, _ = QFileDialog.getOpenFileName(self, "Import CSV Dataset", "", 
                                                  "CSV Files (*.csv);;All Files (*)", options=options)
        
        if file_path:
            try:
                # Load and validate data
                self.df = pd.read_csv(file_path, header=None)
                
                # Check if all data is numerical
                # Fixed the deprecated applymap method
                is_numeric = True
                for col in self.df.columns:
                    if not pd.to_numeric(self.df[col], errors='coerce').notna().all():
                        is_numeric = False
                        break
                
                if not is_numeric:
                    QMessageBox.warning(self, "Invalid Data", "Dataset contains non-numerical values.")
                    return
                
                # Set column names as Feature 1, Feature 2, etc.
                self.df.columns = [f"Feature {i+1}" for i in range(self.df.shape[1])]
                
                # Display data in table
                model = PandasModel(self.df)
                self.table_view.setModel(model)
                
                # Update file path label
                self.file_path_label.setText(os.path.basename(file_path))
                self.file_path_label.setStyleSheet("color: #000;")
                
                # Store the raw data for clustering
                self.data = self.df.values
                
                # Enable run button
                self.run_btn.setEnabled(True)
                
                self.statusBar().showMessage(f"Loaded dataset with {self.df.shape[0]} samples and {self.df.shape[1]} features")
                
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to load dataset: {str(e)}")
    
    def run_clustering(self):
        if self.data is None:
            return
        
        # Get parameters
        method = self.method_combo.currentText()
        k = self.k_spinbox.value()
        threads = self.threads_spinbox.value()
        
        try:
            self.statusBar().showMessage(f"Running {method} clustering with k={k}...")
            start_time = time.time()
            
            # Run selected clustering algorithm
            if method == "K-Means":
                centroids, assignments, clusters = kmeans(self.data.tolist(), k)
                # Convert assignments to numpy array for consistent handling
                assignments = np.array(assignments)
                medoid_indices = None
                
            elif method == "PAM (K-Medoids)":
                assignments, medoid_indices = pam(self.data, k)
                # Convert to numpy arrays
                assignments = np.array(assignments)
                medoid_indices = np.array(medoid_indices)
                
            else:  # Hybrid + Distributed
                medoids, medoid_indices, assignments = hybrid_kmeans_kmedoids(self.data, k, threads)
                # These should already be numpy arrays
            
            execution_time = time.time() - start_time
            
            # Update data table with cluster assignments
            self.df["Cluster"] = assignments
            model = PandasModel(self.df)
            self.table_view.setModel(model)
            
            # Calculate and display metrics
            self.display_metrics(self.data, assignments, execution_time, medoid_indices)
            
            # Create visualization
            self.create_visualization(self.data, assignments, medoid_indices, k, method)
            
            self.statusBar().showMessage(f"Clustering completed in {execution_time:.4f} seconds")
            
        except Exception as e:
            QMessageBox.critical(self, "Error", f"Clustering failed: {str(e)}")
            import traceback
            traceback.print_exc()
    
    def display_metrics(self, data, assignments, execution_time, medoid_indices=None):
        # Calculate silhouette score
        try:
            silhouette = silhouette_score(data, assignments)
        except:
            silhouette = "N/A (requires 2+ points per cluster)"
        
        # Calculate intra-cluster inertia (sum of squared distances to cluster center)
        unique_clusters = np.unique(assignments)
        intra_inertia = 0
        centers = []
        
        for cluster_idx in unique_clusters:
            cluster_points = data[assignments == cluster_idx]
            if len(cluster_points) > 0:
                center = np.mean(cluster_points, axis=0)
                centers.append(center)
                intra_inertia += np.sum(np.linalg.norm(cluster_points - center, axis=1) ** 2)
        
        # Calculate inter-cluster distance (average distance between cluster centers)
        inter_distance = 0
        if len(centers) > 1:
            count = 0
            for i in range(len(centers)):
                for j in range(i+1, len(centers)):
                    inter_distance += np.linalg.norm(centers[i] - centers[j])
                    count += 1
            if count > 0:
                inter_distance /= count
        
        # Update labels
        self.execution_time_label.setText(f"Execution Time: {execution_time:.4f} seconds")
        self.silhouette_label.setText(f"Silhouette Score: {silhouette if isinstance(silhouette, str) else silhouette:.4f}")
        self.inertia_label.setText(f"Intra-cluster Inertia: {intra_inertia:.4f}")
        self.intercluster_label.setText(f"Inter-cluster Distance: {inter_distance:.4f}")
    
    def create_visualization(self, data, assignments, medoid_indices, k, method):
        # Clear the plot
        self.plot_canvas.axes.clear()
        
        # Apply PCA for visualization
        pca = PCA(n_components=2)
        reduced_data = pca.fit_transform(data)
        
        # Define colors for clusters
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#FCC419', '#9775FA', '#F783AC', '#A5D8FF', '#C0EB75']
        
        # Plot each cluster
        for cluster_idx in range(k):
            mask = assignments == cluster_idx
            cluster_points = reduced_data[mask]
            if len(cluster_points) > 0:
                self.plot_canvas.axes.scatter(
                    cluster_points[:, 0], cluster_points[:, 1],
                    color=colors[cluster_idx % len(colors)],
                    label=f"Cluster {cluster_idx + 1}",
                    alpha=0.7
                )
        
        # Plot centroids or medoids
        if medoid_indices is not None and len(medoid_indices) > 0:
            # Plot medoids
            medoid_points = reduced_data[medoid_indices]
            self.plot_canvas.axes.scatter(
                medoid_points[:, 0], medoid_points[:, 1],
                color='black', marker='+', s=200, linewidth=2,
                label="Medoids"
            )
        elif method == "K-Means":
            # For K-Means, compute and plot centroids
            centroids = []
            for cluster_idx in range(k):
                cluster_points = data[assignments == cluster_idx]
                if len(cluster_points) > 0:
                    centroids.append(np.mean(cluster_points, axis=0))
            
            if centroids:
                centroids = np.array(centroids)
                reduced_centroids = pca.transform(centroids)
                self.plot_canvas.axes.scatter(
                    reduced_centroids[:, 0], reduced_centroids[:, 1],
                    color='black', marker='+', s=200, linewidth=2,
                    label="Centroids"
                )
        
        # Add labels and legend
        self.plot_canvas.axes.set_title(f"{method} Clustering Visualization")
        self.plot_canvas.axes.set_xlabel("Principal Component 1")
        self.plot_canvas.axes.set_ylabel("Principal Component 2")
        self.plot_canvas.axes.legend(loc='upper right')
        self.plot_canvas.axes.grid(True, linestyle='--', alpha=0.7)
        
        # Redraw the canvas
        self.plot_canvas.draw()
    
    def clear_all(self):
        # Reset data
        self.data = None
        self.df = None
        
        # Reset UI elements
        self.file_path_label.setText("No file selected")
        self.file_path_label.setStyleSheet("color: #888;")
        self.method_combo.setCurrentIndex(0)
        self.k_spinbox.setValue(3)
        self.threads_spinbox.setValue(4)
        self.run_btn.setEnabled(False)
        
        # Clear table view
        self.table_view.setModel(None)
        
        # Clear plot
        self.plot_canvas.axes.clear()
        self.plot_canvas.draw()
        
        # Reset metrics
        self.execution_time_label.setText("Execution Time: N/A")
        self.silhouette_label.setText("Silhouette Score: N/A")
        self.inertia_label.setText("Intra-cluster Inertia: N/A")
        self.intercluster_label.setText("Inter-cluster Distance: N/A")
        
        # Clear status bar
        self.statusBar().showMessage("")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle('Fusion')  # Modern look
    window = ClusteringApp()
    window.show()
    sys.exit(app.exec_())