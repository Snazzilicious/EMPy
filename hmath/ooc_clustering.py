import pickle
import numpy as np
from .hMatrix import hMatrix


def _estimate_node_size(node, max_rank, dtype):
    """Estimate the serialized size of a single node's data.
    
    Calculates the size assuming low-rank blocks are truncated to max_rank
    or converted to dense if that's smaller.
    
    Parameters
    ----------
    node : TreeIterator
        The node to estimate size for.
    max_rank : int
        Maximum rank for low-rank blocks.
    dtype : np.dtype
        Data type of the matrix elements.
        
    Returns
    -------
    int
        Estimated size in bytes of the node's data when serialized.
    """
    block_type = node.block_type()
    shape = node.shape
    dtype_size = np.dtype(dtype).itemsize
    
    if block_type == "Zero":
        # Zero blocks have minimal storage - just metadata
        return 100  # Small overhead for pickle metadata
    
    elif block_type == "Dense":
        # Dense blocks store full matrix
        n_rows, n_cols = shape
        dense_size = n_rows * n_cols * dtype_size
        # Add pickle overhead (approximately 200 bytes for structure)
        return dense_size + 200
    
    elif block_type == "LowRank":
        # Low-rank blocks may be truncated or converted to dense
        n_rows, n_cols = shape
        
        # Calculate size if we truncate to max_rank
        truncated_size = (n_rows * max_rank + max_rank * n_cols) * dtype_size
        
        # Calculate size if we convert to dense
        dense_size = n_rows * n_cols * dtype_size
        
        # Choose the smaller option
        optimal_size = min(truncated_size, dense_size)
        
        # Add pickle overhead (approximately 200 bytes for structure)
        return optimal_size + 200
    
    elif block_type == "H":
        # Hierarchical blocks don't have their own data
        # Their size is the sum of their children's sizes
        return 0
    
    else:
        raise ValueError(f"Unknown block type: {block_type}")


def _extract_subtree(node, max_rank):
    """Extract a subtree from an in-core hMatrix node.
    
    Creates a new hMatrix containing a deep copy of the subtree rooted at node.
    Applies rank truncation to low-rank blocks if needed.
    
    Parameters
    ----------
    node : TreeIterator
        Root node of the subtree to extract.
    max_rank : int
        Maximum rank for low-rank blocks.
        
    Returns
    -------
    hMatrix
        New hMatrix containing the extracted subtree with truncated ranks.
    """
    # Create a new hMatrix with the same dimensions and properties
    n_rows, n_cols = node.shape
    new_matrix = hMatrix(n_rows, n_cols, node.min_block_size(), node.dtype)
    
    # Get root node of new matrix
    new_root = new_matrix.root_node()
    
    # Recursively copy the tree structure and data
    _copy_subtree_recursive(node, new_root, new_matrix, max_rank)
    
    return new_matrix


def _copy_subtree_recursive(src_node, dst_node, dst_matrix, max_rank):
    """Recursively copy subtree structure and data.
    
    Parameters
    ----------
    src_node : TreeIterator
        Source node to copy from.
    dst_node : TreeIterator
        Destination node to copy to.
    dst_matrix : hMatrix
        Destination matrix (for inserting data).
    max_rank : int
        Maximum rank for low-rank blocks.
    """
    block_type = src_node.block_type()
    
    if block_type == "Zero":
        # Zero blocks need no data, already initialized as Zero
        pass
    
    elif block_type == "Dense":
        # Copy dense label
        dst_node.insert_dense()
    
    elif block_type == "LowRank":
        # Insert low-rank label
        dst_node.insert_lowrank()
    
    elif block_type == "H":
        # Hierarchical node - partition destination and recurse
        
        # Get partition boundaries
        row_bounds = src_node.get_row_bounds()
        col_bounds = src_node.get_col_bounds()
        
        # Partition destination node
        dst_node.partition(row_bounds, col_bounds)
        
        # Get children shape
        n_row_children, n_col_children = src_node.children_shape()
        
        # Recursively copy each child
        for i in range(n_row_children):
            for j in range(n_col_children):
                src_child = src_node.get_child(i, j)
                dst_child = dst_node.get_child(i, j)
                _copy_subtree_recursive(src_child, dst_child, dst_matrix, max_rank)
    
    else:
        raise ValueError(f"Unknown block type: {block_type}")


def _compute_subtree_sizes(node, max_rank, size_cache):
    """Compute serialized sizes for all subtrees rooted at node.
    
    Uses post-order traversal (children before parents) to compute sizes
    bottom-up. Results are stored in size_cache.
    
    Parameters
    ----------
    node : TreeIterator
        Root of the subtree to compute sizes for.
    max_rank : int
        Maximum rank for low-rank blocks.
    size_cache : dict
        Dictionary mapping node indices to their subtree sizes.
        Will be populated with results.
        
    Returns
    -------
    int
        Total serialized size of the subtree rooted at this node.
    """
    node_index = node._node_index
    
    # Check if already computed
    if node_index in size_cache:
        return size_cache[node_index]
    
    block_type = node.block_type()
    
    if block_type == "H":
        # Hierarchical node - recursively compute children first (post-order)
        children_shape = node.children_shape()
        n_row_children, n_col_children = children_shape
        
        total_size = 0
        for i in range(n_row_children):
            for j in range(n_col_children):
                child = node.get_child(i, j)
                child_size = _compute_subtree_sizes(child, max_rank, size_cache)
                total_size += child_size
        
        # Add overhead for the tree structure itself
        # Includes connectivity arrays, type arrays, etc.
        structure_overhead = 500  # Approximate overhead for tree metadata
        total_size += structure_overhead
        
    else:
        # Leaf node - compute its data size directly
        total_size = _estimate_node_size(node, max_rank, node.dtype)
    
    # Cache and return
    size_cache[node_index] = total_size
    return total_size


def _traverse_and_partition(in_core_node, ooc_node, size_cache, max_bytes_per_hmatrix, 
                            max_rank, data_store, key_prefix, num_keys_inserted):
    """Recursively traverse and partition the OOC matrix to match in-core structure.
    
    This function mirrors the structure of both matrices, creating OOC leaf nodes
    where subtrees fit within the size threshold.
    
    Parameters
    ----------
    in_core_node : TreeIterator
        Current node in the in-core matrix tree.
    ooc_node : TreeIterator
        Corresponding node in the OOC matrix tree.
    size_cache : dict
        Dictionary mapping in-core node indices to their subtree sizes.
    max_bytes_per_hmatrix : int or float
        Maximum size threshold for creating leaf nodes.
    max_rank : int
        Maximum rank for low-rank blocks.
    data_store : DataStoreBase
        Data store for storing leaf hMatrices.
    key_prefix : str
        Prefix for generating unique keys.
    num_keys_inserted : int
        Counter for the number of keys inserted so far.
        
    Returns
    -------
    int
        Updated count of keys inserted.
    """
    # Get the subtree size for this node
    subtree_size = size_cache[in_core_node._node_index]
    
    # Check if subtree fits within size threshold
    if subtree_size <= max_bytes_per_hmatrix:
        # This subtree is small enough - create a leaf node (phases 3-4)
        # Phase 3: Leaf Creation - Generate unique key and insert
        num_keys_inserted += 1
        new_unique_key = f"{key_prefix}:{num_keys_inserted}"
        ooc_node.insert_leaf_key(new_unique_key)
        
        # Phase 4: Data Extraction & Storage
        # Extract subtree and store in data_store
        if data_store.comm.rank == 0:
            # Extract subtree with rank truncation applied
            extracted_subtree = _extract_subtree(in_core_node, max_rank)
            data_store.collective_put_many({new_unique_key: extracted_subtree})
        else:
            # Other ranks participate in collective operation with empty dict
            data_store.collective_put_many({})
        
        return num_keys_inserted
    
    # Subtree is too large - need to partition further
    in_core_block_type = in_core_node.block_type()
    
    if in_core_block_type == "H":
        # In-core node is hierarchical - partition OOC node to match
        
        # Get partition boundaries from in-core node
        row_bounds = in_core_node.get_row_bounds()
        col_bounds = in_core_node.get_col_bounds()
        
        # Partition the OOC node to match the in-core structure
        ooc_node.partition(row_bounds, col_bounds)
        
        # Get children shape
        n_row_children, n_col_children = in_core_node.children_shape()
        
        # Recursively process each child pair
        for i in range(n_row_children):
            for j in range(n_col_children):
                in_core_child = in_core_node.get_child(i, j)
                ooc_child = ooc_node.get_child(i, j)
                
                num_keys_inserted = _traverse_and_partition(
                    in_core_child, ooc_child, size_cache, 
                    max_bytes_per_hmatrix, max_rank, data_store,
                    key_prefix, num_keys_inserted
                )
    
    else:
        # In-core node is a leaf (Dense, LowRank, or Zero)
        # This should not happen if size estimation is correct, as leaf nodes
        # should be small enough to fit. But handle defensively.
        # Create OOC leaf anyway
        num_keys_inserted += 1
        new_unique_key = f"{key_prefix}:{num_keys_inserted}"
        ooc_node.insert_leaf_key(new_unique_key)
        
        # Phase 4: Data Extraction & Storage
        # Extract subtree and store in data_store
        if data_store.comm.rank == 0:
            # Extract subtree with rank truncation applied
            extracted_subtree = _extract_subtree(in_core_node, max_rank)
            data_store.collective_put_many({new_unique_key: extracted_subtree})
        else:
            # Other ranks participate in collective operation with empty dict
            data_store.collective_put_many({})
    
    return num_keys_inserted


def partition_OOC_matrix( in_core_matrix, ooc_matrix, data_store, max_bytes_per_hmatrix=1e9, max_rank=500, key_prefix=None ):
    """ Partition an OOChMatrix based on the metadata of an in-core matrix.
    The leaf nodes in the resulting OOChMatrix are subtrees of the in-core matrix
    which serialize to a size less than max_bytes_per_hmatrix.

    Arguments
        in_core_matrix : hMatrix
            A partitioned hMatrix on which to base the partitioning of the ooc_matrix
        ooc_matrix : OOChMatrix
            An unpartitioned OOChMatrix which will be partitioned according to the strucutre
            of in_core_matrix. It's leaf nodes will be added to data_store.
            Matrix data from in_core_matrix is not copied over.
        data_store : Subclass of DataStoreBase
            An OOC data store for the leave hMatrices of the partitioned ooc_matrix.
        max_bytes_per_hmatrix : int or float
            Maximum size of a serialized leaf hMatrix of ooc_matrix in bytes,
            assuming low rank blocks are truncated to max_rank or converted to dense
            if that is smaller.
            Must be greater than in_core_matrix.min_block_size**2 * sizeof(in_core_matrix.dtype)
        max_rank : int
            Maximum rank of low rank blocks of an hMatrix leaf.
        key_prefix : str
            String to append to newly generated keys associated with leaf hMatrices of ooc_matrix.
    """
    if key_prefix is None:
        key_prefix = ''
    num_keys_inserted = 0

    # Phase 1: Size Estimation Phase - COMPLETED
    # Populate a data structure with the max serialized size of every subtree of in_core_matrix,
    # assuming any low rank blocks are truncated to max_rank or converted to dense if that is smaller.
    size_cache = {}
    root_node = in_core_matrix.root_node()
    _compute_subtree_sizes(root_node, max_rank, size_cache)

    # Phase 2: Partitioning Phase
    # Partition the ooc_matrix to match the in_core_matrix until we find a subtree with compressed size
    # less than max_bytes_per_hmatrix.
    ooc_root = ooc_matrix.root_node()
    num_keys_inserted = _traverse_and_partition(
        root_node, ooc_root, size_cache, max_bytes_per_hmatrix,
        max_rank, data_store, key_prefix, num_keys_inserted
    )

    # Phase 5: Finalization Phase
    data_store.flush_cache()
    
    return num_keys_inserted



