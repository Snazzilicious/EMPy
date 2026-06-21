import numpy as np
from .hMatrix import (
    TreeIterator,
    Slice,
    block_index,
    block_begin,
    block_size,
    num_blocks,
    on_block_boundary,
    parse_slice_key,
)

class dhMatrix:
    """Distributed hierarchical matrix (dhMatrix) container.

    Represents a coarse distributed tree where leaves are standard sequential
    hMatrix instances, distributed across MPI ranks.
    """
    def __init__(self, n_rows, n_cols, dist_block_size=65536, local_min_block_size=256, dtype=np.complex128, comm=None):
        self._dist_block_size = dist_block_size
        self._local_min_block_size = local_min_block_size
        self._dtype = dtype
        
        if comm is None:
            from mpi4py import MPI
            self.comm = MPI.COMM_WORLD
        else:
            self.comm = comm
            
        self.rank = self.comm.Get_rank()
        self.size = self.comm.Get_size()
        
        # Distributed topology (replicated across all ranks)
        self._connectivity = [None]
        self._types = ["Zero"]
        self._shapes = [(n_rows, n_cols)]
        self._owners = [None]
        
        # Local storage for owned leaves: node_index -> hMatrix
        self._local_matrices = {}

    def shape(self, node=None):
        if node is None:
            return self.shape(self.root_node())
        else:
            return self._shapes[node._node_index]

    @property
    def dtype(self):
        return self._dtype
    
    def min_block_size(self):
        return self._dist_block_size
    
    def root_node(self):
        return TreeIterator(self, 0)
        
    def __getitem__(self, key):
        (nr, nc) = self.shape()
        row_begin, row_end, col_begin, col_end = parse_slice_key(key, nr, nc)
        return self.slice(self.root_node(), row_begin, row_end, col_begin, col_end)
    
    def validate_iterator(self, node):
        if not isinstance(node, TreeIterator):
            raise TypeError("node reference is not a TreeIterator")
        if node._parent_matrix is not self:
            raise ValueError("node is not associated with this dhMatrix")
    
    def block_type(self, node):
        return self._types[node._node_index]
    
    def owner(self, node):
        self.validate_iterator(node)
        return self._owners[node._node_index]

    def partition(self, node, row_parts, col_parts):
        self.validate_iterator(node)
        nrows, ncols = self.shape(node)
        block_size_val = self._dist_block_size
        
        if self.block_type(node) != "Zero":
            raise ValueError("Cannot partition non-Zero node")
        
        # validation of parts
        if not all([v < row_parts[i+1] for i, v in enumerate(row_parts[:-1])]):
            raise ValueError("Row partitions not strictly increasing")
        if not all([v < col_parts[i+1] for i, v in enumerate(col_parts[:-1])]):
            raise ValueError("Col partitions not strictly increasing")
        if not all([v >= 0 and v <= nrows for v in row_parts]):
            raise ValueError("Row partitions out of bounds")
        if not all([v >= 0 and v <= ncols for v in col_parts]):
            raise ValueError("Col partitions out of bounds")
            
        row_parts = [0] + [i for i in row_parts if 0 < i < nrows] + [nrows]
        col_parts = [0] + [i for i in col_parts if 0 < i < ncols] + [ncols]
    
        self._connectivity[node._node_index] = np.zeros((len(row_parts)-1, len(col_parts)-1), dtype=np.uint64)
        self._types[node._node_index] = "H"
        self._owners[node._node_index] = None
        
        for i, (row_begin, row_end) in enumerate(zip(row_parts[:-1], row_parts[1:])):
            for j, (col_begin, col_end) in enumerate(zip(col_parts[:-1], col_parts[1:])):
                nr = row_end - row_begin
                nc = col_end - col_begin
            
                self._connectivity.append(None)
                self._types.append("Zero")
                self._shapes.append((nr, nc))
                self._owners.append(None)
            
                self._connectivity[node._node_index][i, j] = len(self._connectivity) - 1

    def insert_leaf(self, node, owner_rank, h_mat=None):
        self.validate_iterator(node)
        btype = self.block_type(node)
        
        if btype != "Zero" and btype != "Leaf":
            raise ValueError(f"Cannot insert Leaf into {btype}")
        
        shape = self.shape(node)
        if h_mat is not None:
            if h_mat.shape() != shape:
                raise ValueError("Shape mismatch on leaf insertion")
            if self.rank == owner_rank:
                self._local_matrices[node._node_index] = h_mat
        else:
            if self.rank == owner_rank:
                from .hMatrix import hMatrix as SeqHMatrix
                self._local_matrices[node._node_index] = SeqHMatrix(
                    shape[0], shape[1], min_block_size=self._local_min_block_size, dtype=self._dtype
                )
                
        self._types[node._node_index] = "Leaf"
        self._owners[node._node_index] = owner_rank

    def get_leaf_data(self, node):
        self.validate_iterator(node)
        if self.block_type(node) != "Leaf":
            raise ValueError("Requested leaf data from non-Leaf node.")
        if self._owners[node._node_index] != self.rank:
            raise ValueError("Current rank does not own this leaf block.")
        return self._local_matrices[node._node_index]

    def children_shape(self, node):
        return self._connectivity[node._node_index].shape
    
    def get_child(self, node, i, j):
        return TreeIterator(self, self._connectivity[node._node_index][i, j])
    
    def get_row_bounds(self, node):
        self.validate_iterator(node)
        if self.block_type(node) != "H":
            n, _ = self.shape(node)
            return np.array([0, n], dtype=np.uint64)
        else:
            nchild = self.children_shape(node)[0]
            bounds = np.zeros(nchild+1, dtype=np.uint64)
            for i in range(nchild):
                bounds[i+1] = bounds[i] + self.shape(self.get_child(node, i, 0))[0]
            return bounds
            
    def get_col_bounds(self, node):
        self.validate_iterator(node)
        if self.block_type(node) != "H":
            _, n = self.shape(node)
            return np.array([0, n], dtype=np.uint64)
        else:
            nchild = self.children_shape(node)[1]
            bounds = np.zeros(nchild+1, dtype=np.uint64)
            for i in range(nchild):
                bounds[i+1] = bounds[i] + self.shape(self.get_child(node, 0, i))[1]
            return bounds

    def slice(self, node, row_begin, row_end, col_begin, col_end):
        self.validate_iterator(node)
        nrows, ncols = self.shape(node)
        block_size_val = self._dist_block_size
        
        if not all([on_block_boundary(block_size_val, nrows, v) for v in [row_begin, row_end]]):
            raise ValueError("Row slice limit not on block boundary")
        if not all([on_block_boundary(block_size_val, ncols, v) for v in [col_begin, col_end]]):
            raise ValueError("Col slice limit not on block boundary")
        
        fits_in_child = True
        while fits_in_child and self.block_type(node) == "H":
            row_bounds = self.get_row_bounds(node)
            col_bounds = self.get_col_bounds(node)
            
            row_block = np.searchsorted(row_bounds, row_begin, side='right') - 1
            col_block = np.searchsorted(col_bounds, col_begin, side='right') - 1
        
            fits_in_child = row_end <= row_bounds[row_block+1] and col_end <= col_bounds[col_block+1]
            
            if fits_in_child:
                row_begin -= row_bounds[row_block]
                row_end -= row_bounds[row_block]
                col_begin -= col_bounds[col_block]
                col_end -= col_bounds[col_block]
                node = self.get_child(node, row_block, col_block)
            
        return Slice(node, row_begin, row_end, col_begin, col_end)


def partition_block_cyclic(dhmat):
    """Partition the root node of a dhMatrix using a 2D block-cyclic layout."""
    n_rows, n_cols = dhmat.shape()
    block_size_val = dhmat._dist_block_size
    
    n_row_blocks = num_blocks(block_size_val, n_rows)
    n_col_blocks = num_blocks(block_size_val, n_cols)
    
    size = dhmat.size
    Pr = int(np.sqrt(size))
    while size % Pr != 0:
        Pr -= 1
    Pc = size // Pr
    
    row_bounds = [block_begin(block_size_val, n_rows, i) for i in range(n_row_blocks + 1)]
    col_bounds = [block_begin(block_size_val, n_cols, j) for j in range(n_col_blocks + 1)]
    
    root = dhmat.root_node()
    dhmat.partition(root, row_bounds[1:-1], col_bounds[1:-1])
    
    for i in range(n_row_blocks):
        for j in range(n_col_blocks):
            child = dhmat.get_child(root, i, j)
            owner_rank = (i % Pr) * Pc + (j % Pc)
            dhmat.insert_leaf(child, owner_rank)


def get_node_iterator(node_or_slice):
    """Retrieve the underlying TreeIterator for a node or a Slice."""
    curr = node_or_slice
    while hasattr(curr, "_parent_node"):
        curr = curr._parent_node
    return curr


def get_local_slice_or_matrix(dhmat, slice_or_node):
    """Get the local sequential hMatrix slice corresponding to a dhMatrix slice/node."""
    node = get_node_iterator(slice_or_node)
    local_hmat = dhmat.get_leaf_data(node)
    if hasattr(slice_or_node, "_row_begin"):  # It's a Slice
        return local_hmat[slice_or_node._row_begin:slice_or_node._row_end, slice_or_node._col_begin:slice_or_node._col_end]
    else:  # It's a TreeIterator (the whole leaf node)
        return local_hmat[:, :]


def _copy_tree(src, dst):
    """Recursively copy block structure and matrices from src to dst hMatrix nodes."""
    btype = src.block_type()
    if btype == "Zero":
        pass
    elif btype == "Dense":
        dst.insert_dense(src.get_dense_data())
    elif btype == "LowRank":
        L, R = src.get_lowrank_data()
        dst.insert_lowrank(L, R)
    elif btype == "H":
        row_bounds = src.get_row_bounds()
        col_bounds = src.get_col_bounds()
        dst.partition(row_bounds[1:-1], col_bounds[1:-1])
        n_row_child, n_col_child = dst.children_shape()
        for i in range(n_row_child):
            for j in range(n_col_child):
                _copy_tree(src.get_child(i, j), dst.get_child(i, j))


def extract_hmatrix(seq_slice):
    """Create a new standalone hMatrix representing only the slice's contents."""
    from .hMatrix import hMatrix as SeqHMatrix
    shape = seq_slice.shape
    min_block_size = seq_slice.min_block_size()
    dtype = seq_slice.dtype
    
    new_hmat = SeqHMatrix(shape[0], shape[1], min_block_size=min_block_size, dtype=dtype)
    _copy_tree(seq_slice, new_hmat.root_node())
    return new_hmat

