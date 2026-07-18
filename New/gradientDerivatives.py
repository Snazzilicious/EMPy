import numpy as np

def gradient(f, tet_centroids, connectivity):
    """ Compute the gradient of a function defined on the nodes of a triangulation.
        
        Args:
            f: array-like of shape (num_tets,) 
                The value of the function at each node.
            tet_centroids: array-like of shape (num_tets, 3) 
                The coordinates of the centroid of each tetrahedron.
            connectivity: array-like of shape (num_tets, max_num_neighbors) 
                connectivity[i] is the indices of tets neighboring tet i.
        
        Returns:
            grad_f: array-like of shape (num_tets, 3) 
                The gradient of the function at each tet centroid.
    """
    f = np.asarray(f)
    centroids = np.asarray(tet_centroids)
    conn = np.asarray(connectivity)
    
    num_tets = len(f)
    grad_f = np.zeros((num_tets, 3))
    
    for i in range(num_tets):
        # Retrieve neighbor indices for the current tetrahedron
        neighbors = conn[i]
        
        # Filter out invalid indices (e.g., negative padding, self-referencing, or out-of-bounds)
        valid_neighbors = neighbors[(neighbors >= 0) & (neighbors < num_tets) & (neighbors != i)]
        
        if len(valid_neighbors) < 3:
            # We need at least 3 non-coplanar neighbors to resolve a 3D gradient vector
            continue
            
        # Delta position vector to each neighbor: shape (num_neighbors, 3)
        dx = centroids[valid_neighbors] - centroids[i]
        
        # Delta function values: shape (num_neighbors,)
        df = f[valid_neighbors] - f[i]
        
        # Compute distances to neighbors and avoid division by zero
        distances = np.linalg.norm(dx, axis=1)
        distances = np.maximum(distances, 1e-12)
        
        # Weight equations inversely proportional to distance (WLS)
        weights = 1.0 / distances
        
        # Scale the equations: A * grad = b
        A = dx * weights[:, np.newaxis]
        b = df * weights
        
        # Solve the overdetermined linear system
        grad_i, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        grad_f[i] = grad_i
        
    return grad_f




def del2(grad_f, tet_centroids, connectivity):
    """ Compute the divergence of the gradient (Laplacian) of a function defined on the nodes of a triangulation.
        
        Args:
            grad_f: array-like of shape (num_tets, 3) 
                The gradient of the function at each node.
            tet_centroids: array-like of shape (num_tets, 3) 
                The coordinates of the centroid of each tetrahedron.
            connectivity: array-like of shape (num_tets, max_num_neighbors) 
                connectivity[i] is the indices of tets neighboring tet i.
        
        Returns:
            div_grad_f: array-like of shape (num_tets,) 
                The divergence of the gradient of the function at each tet centroid (scalar field).
    """
    grad_f = np.asarray(grad_f)
    centroids = np.asarray(tet_centroids)
    conn = np.asarray(connectivity)
    
    num_tets = len(grad_f)
    div_grad_f = np.zeros(num_tets)
    
    for i in range(num_tets):
        # Retrieve neighbor indices for the current tetrahedron
        neighbors = conn[i]
        
        # Filter out invalid indices (e.g., negative padding, self-referencing, or out-of-bounds)
        valid_neighbors = neighbors[(neighbors >= 0) & (neighbors < num_tets) & (neighbors != i)]
        
        if len(valid_neighbors) < 3:
            # We need at least 3 non-coplanar neighbors to resolve a 3D gradient vector
            continue
            
        # Delta position vector to each neighbor: shape (num_neighbors, 3)
        dx = centroids[valid_neighbors] - centroids[i]
        
        # Delta of the gradient vectors: shape (num_neighbors, 3)
        df = grad_f[valid_neighbors] - grad_f[i]
        
        # Compute distances to neighbors and avoid division by zero
        distances = np.linalg.norm(dx, axis=1)
        distances = np.maximum(distances, 1e-12)
        
        # Weight equations inversely proportional to distance (WLS)
        weights = 1.0 / distances
        
        # Scale the equations: A * J = b
        A = dx * weights[:, np.newaxis]
        b = df * weights[:, np.newaxis]
        
        # Solve the overdetermined linear system for the 3x3 Jacobian matrix
        J, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        
        # The divergence is the trace of the Jacobian matrix
        div_grad_f[i] = np.trace(J)
        
    return div_grad_f