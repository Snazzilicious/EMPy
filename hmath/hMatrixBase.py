
import numpy as np


'''Block boundary routines
'''
def num_blocks( min_block_size, length ):
    return max( 1, length // min_block_size )

def block_size( min_block_size, length, block_index ):
    if length < min_block_size :
        return length
    remainder = length % min_block_size
    return min_block_size + ( block_index < remainder )

def block_begin( min_block_size, length, block_index ):
    remainder = length % min_block_size
    return min_block_size * block_index + min( remainder, block_index )

def block_index( min_block_size, length, position ):
    remainder = length % min_block_size
    position_part1 = min( position, remainder * (min_block_size+1) )
    position_part2 = position - position_part1
    return ( position_part1 // (min_block_size+1) ) + ( position_part2 // min_block_size )

def on_block_boundary( min_block_size, length, position ):
    if position == length :
        return True
    index = block_index( min_block_size, length, position )
    return position == block_begin( min_block_size, length, index )


def get_limits( s, n ):

    if not isinstance( s, slice ):
        raise TypeError("hMatrices can only be indexed with slices (':')") 

    if s.start is not None and not -int(n) <= s.start < n :
        raise ValueError(f"Start index {s.start} is out of bounds for axis with size {n}")
    if s.stop is not None and not -int(n) < s.stop <= n :
        raise ValueError(f"End index {s.stop} is out of bounds for axis with size {n}")

    begin, end, stride = s.indices(n)

    if stride != 1 :
        raise ValueError("hMatrices do not support strided slices")
    if begin >= end :
        raise ValueError(f"Slice limits out of order {begin}:{end}")

    return begin,end

def parse_slice_key( key, nrows, ncols ):
    if len(key) != 2:
        raise ValueError(f"Incorrect number of indices for matrix: {len(key)} were indexed.")

    row_begin, row_end = get_limits( key[0], nrows )
    col_begin, col_end = get_limits( key[1], ncols )

    return row_begin, row_end, col_begin, col_end



class HBlock:
    """One node in the H-matrix block tree.

    Each block owns its type, shape, children grid, and leaf data directly.
    This eliminates the need for parallel flat-lists and a separate matrix pool.

    Attributes
    ----------
    nrows, ncols : int
        Dimensions of this block.
    btype : str
        One of ``"Zero"``, ``"Dense"``, ``"LowRank"``, ``"H"``, or
        subclass-specific types (e.g. ``"Leaf"`` for ``OOChMatrix``).
    parent : HBlock or None
        Parent block in the tree, or ``None`` for the root.
    data : object
        Leaf payload. Interpretation depends on ``btype``:

        * ``"Dense"``   — ``np.ndarray`` of shape ``(nrows, ncols)``
        * ``"LowRank"`` — ``(L, R)`` tuple of ``np.ndarray``
        * ``"Leaf"``    — opaque key (used by ``OOChMatrix``)
        * otherwise     — ``None``
    """

    __slots__ = (
        "nrows", "ncols", "btype", "parent",
        "_children", "_n_row_children", "_n_col_children",
        "data",
    )

    def __init__( self, nrows, ncols, parent=None ):
        self.nrows = nrows
        self.ncols = ncols
        self.btype = "Zero"
        self.parent = parent
        self._children = None        # dict[(i,j): HBlock] once partitioned
        self._n_row_children = 0
        self._n_col_children = 0
        self.data = None

    # ------------------------------------------------------------------
    # Conveniences
    # ------------------------------------------------------------------

    @property
    def shape( self ):
        return ( self.nrows, self.ncols )

    @property
    def is_leaf( self ):
        """True if this block has no children (Zero / Dense / LowRank)."""
        return self._children is None

    def get_child( self, i, j ):
        """Return the child block at grid position *(i, j)*.

        Parameters
        ----------
        i, j : int
            Row and column indices in the child grid.

        Returns
        -------
        HBlock
        """
        return self._children[(i, j)]

    def iter_children( self ):
        """Yield ``(i, j, child)`` tuples in row-major order."""
        for i in range( self._n_row_children ):
            for j in range( self._n_col_children ):
                yield i, j, self._children[(i, j)]

    def __repr__( self ):
        grid = f"{self._n_row_children}×{self._n_col_children}"
        return f"HBlock({self.btype}, shape={self.shape}, children={grid})"



class BlockViewBase:
    """A view representing a specific block (HBlock) in the H-matrix tree.

    Binds the HBlock to its parent matrix context so that data and tree
    operations can be resolved correctly.
    """
    def __init__( self, parent_matrix, block ):
        self._parent_matrix = parent_matrix
        self._block = block

    @property
    def shape( self ):
        return self._block.shape

    @property
    def dtype( self ):
        return self._parent_matrix.dtype

    def min_block_size( self ):
        return self._parent_matrix.min_block_size()

    def block_type( self ):
        return self._block.btype

    def get_row_bounds( self ):
        return self._parent_matrix.get_row_bounds( self )

    def get_col_bounds( self ):
        return self._parent_matrix.get_col_bounds( self )

    def slice( self, row_begin, row_end, col_begin, col_end ):
        return self._parent_matrix.slice( self, row_begin, row_end, col_begin, col_end )

    def partition( self, row_parts, col_parts ):
        self._parent_matrix.partition( self, row_parts, col_parts )

    def children_shape( self ):
        return self._parent_matrix.children_shape( self )

    def get_child( self, i, j ):
        return self._parent_matrix.get_child( self, i, j )

    def insert_dense( self, D=None ):
        self._parent_matrix.insert_dense( self, D )

    def insert_lowrank( self, L=None, R=None ):
        self._parent_matrix.insert_lowrank( self, L, R )

    def get_dense_data( self ):
        return self._parent_matrix.get_dense_data( self )

    def get_lowrank_data( self ):
        return self._parent_matrix.get_lowrank_data( self )

    def rank( self ):
        return self._parent_matrix.rank( self )

    def insert_leaf_key( self, key=None ):
        self._parent_matrix.insert_leaf_key( self, key )

    def get_leaf_data_key( self ):
        return self._parent_matrix.get_leaf_data_key( self )

    def get_leaf_data( self, data_store ):
        return self._parent_matrix.get_leaf_data( self, data_store )

    def __getitem__( self, key ):
        (nr,nc) = self.shape
        row_begin, row_end, col_begin, col_end = parse_slice_key( key, nr, nc )
        return self.slice( row_begin, row_end, col_begin, col_end )


# Maintain TreeIteratorBase as an alias for compatibility and subclass bindings
TreeIteratorBase = BlockViewBase



class SliceBase:
    """A sub-matrix view of a hierarchical block or another slice.

    Provides a read-only subset view. Delegated operations like shape,
    bounds, and slicing are mapped relative to the slice. Mutation methods
    are deliberately not defined to fail cleanly via AttributeError.
    """
    def __init__( self, parent_node, row_begin, row_end, col_begin, col_end ):
        self._parent_node = parent_node
        self._row_begin = row_begin
        self._row_end = row_end
        self._col_begin = col_begin
        self._col_end = col_end

    def get_parent( self ):
        return self._parent_node

    @property
    def shape( self ):
        return ( self._row_end - self._row_begin, self._col_end - self._col_begin )

    @property
    def dtype( self ):
        return self._parent_node.dtype

    def min_block_size( self ):
        return self._parent_node.min_block_size()

    def block_type( self ):
        return self._parent_node.block_type()

    def rank( self ):
        return self._parent_node.rank()

    def get_row_bounds( self ):
        parent_bounds = self._parent_node.get_row_bounds()
        bounds = np.array( [self._row_begin] + [i for i in parent_bounds if self._row_begin < i < self._row_end] + [self._row_end], dtype=np.uint64 )
        return bounds - self._row_begin

    def get_col_bounds( self ):
        parent_bounds = self._parent_node.get_col_bounds()
        bounds = np.array( [self._col_begin] + [i for i in parent_bounds if self._col_begin < i < self._col_end] + [self._col_end], dtype=np.uint64 )
        return bounds - self._col_begin

    def slice( self, row_begin, row_end, col_begin, col_end ):
        row_begin += self._row_begin
        row_end += self._row_begin
        col_begin += self._col_begin
        col_end += self._col_begin
        return self._parent_node.slice( row_begin, row_end, col_begin, col_end )

    def __getitem__( self, key ):
        (nr,nc) = self.shape
        row_begin, row_end, col_begin, col_end = parse_slice_key( key, nr, nc )
        return self.slice( row_begin, row_end, col_begin, col_end )



class hMatrixBase:
    """Hierarchical matrix (H-matrix) container.

    Stores a tree of :class:`HBlock` nodes that can be *Zero*, *Dense*,
    *LowRank*, or hierarchical (*H*). The tree is built by calling
    :meth:`partition` on leaf nodes and populated by subclass-specific
    insert methods.

    Parameters
    ----------
    n_rows, n_cols : int
        Overall dimensions of the matrix.
    min_block_size : int, optional
        Minimum block size for hierarchical partitioning (default 256).
    dtype : np.dtype, optional
        Data type for stored matrices (default ``np.complex128``).
    """

    def __init__( self, n_rows, n_cols, min_block_size=256, dtype=np.complex128 ):
        self._min_block_size = min_block_size
        self._dtype = dtype
        self._root = HBlock( n_rows, n_cols )

    # ------------------------------------------------------------------
    # Basic properties
    # ------------------------------------------------------------------

    def shape( self, node=None ):
        if node is None:
            return self._root.shape
        return node._block.shape

    @property
    def dtype( self ):
        return self._dtype

    def min_block_size( self ):
        return self._min_block_size

    def root_node( self ):
        return self.TreeIterator( self, self._root )

    def __getitem__( self, key ):
        """Slice the matrix using ``matrix[row_slice, col_slice]`` syntax.
        Slice limits must fall on block boundaries.

        Parameters
        ----------
        key : tuple of slices
            A pair of Python slices specifying the row and column ranges.
            Only unit-stride slices are supported.

        Returns
        -------
        Slice
            A ``Slice`` object representing the requested sub-matrix region.
        """
        (nr,nc) = self.shape()
        row_begin, row_end, col_begin, col_end = parse_slice_key( key, nr, nc )
        return self.slice( self.root_node(), row_begin, row_end, col_begin, col_end )

    def validate_iterator( self, node ):
        if not isinstance( node, self.TreeIterator ):
            raise TypeError("node reference is not a TreeIterator")
        if node._parent_matrix is not self:
            raise ValueError("node is not associated with this hMatrix")

    def block_type( self, node ):
        return node._block.btype

    # ------------------------------------------------------------------
    # Tree construction
    # ------------------------------------------------------------------

    def partition( self, node, row_parts, col_parts ):
        """Partition a Zero leaf node into a hierarchical (H) node.

        Parameters
        ----------
        node : TreeIterator
            Iterator pointing to a Zero leaf that will be split.
        row_parts, col_parts : array-like
            Sorted split positions for rows and columns. 0 and the full size are
            implicitly added; positions must lie on block boundaries.

        Returns
        -------
        None
            The matrix structure is updated in-place.

        Raises
        ------
        ValueError
            If the node is not a Zero block, if partitions are unsorted,
            out of bounds, or not aligned with block boundaries.
        """
        self.validate_iterator(node)

        nrows, ncols = self.shape(node)
        block_sz = self.min_block_size()

        if self.block_type(node) != "Zero":
            raise ValueError("Cannot partition non-Zero node")
        # check sorted
        if not all([ v < row_parts[i+1] for i,v in enumerate(row_parts[:-1]) ]) :
            raise ValueError("Row partitions are not strictly increasing")
        if not all([ v < col_parts[i+1] for i,v in enumerate(col_parts[:-1]) ]) :
            raise ValueError("Col partitions are not strictly increasing")
        # check in bounds
        if not all([ 0 <= v <= nrows for v in row_parts ]) :
            raise ValueError("Row partition point out of bounds")
        if not all([ 0 <= v <= ncols for v in col_parts ]) :
            raise ValueError("Col partition point out of bounds")
        # check on block boundaries
        if not all([ on_block_boundary( block_sz, nrows, v ) for v in row_parts ]) :
            raise ValueError("Row partition point not on boundary")
        if not all([ on_block_boundary( block_sz, ncols, v ) for v in col_parts ]) :
            raise ValueError("Col partition point not on boundary")

        row_parts = [0] + [i for i in row_parts if 0 < i < nrows] + [nrows]
        col_parts = [0] + [j for j in col_parts if 0 < j < ncols] + [ncols]

        n_row_ch = len(row_parts) - 1
        n_col_ch = len(col_parts) - 1

        block = node._block
        block.btype = "H"
        block._children = {}
        block._n_row_children = n_row_ch
        block._n_col_children = n_col_ch

        for i, (rb, re) in enumerate( zip( row_parts[:-1], row_parts[1:] ) ):
            for j, (cb, ce) in enumerate( zip( col_parts[:-1], col_parts[1:] ) ):
                child = HBlock( re - rb, ce - cb, parent=block )
                block._children[(i, j)] = child

    # ------------------------------------------------------------------
    # Tree traversal
    # ------------------------------------------------------------------

    def children_shape( self, node ):
        """Return the ``(n_row_children, n_col_children)`` grid shape of a node.

        Parameters
        ----------
        node : TreeIterator
            The node whose children grid is queried.

        Returns
        -------
        tuple of int
            ``(n_row_children, n_col_children)`` for hierarchical nodes.
        """
        b = node._block
        return ( b._n_row_children, b._n_col_children )

    def get_child( self, node, i, j ):
        """Return a TreeIterator for the child block at position *(i, j)*.

        Parameters
        ----------
        node : TreeIterator
            Parent hierarchical node whose children are being accessed.
        i, j : int
            Row and column indices into the parent's child grid.

        Returns
        -------
        TreeIterator
            Iterator pointing to the specified child block.
        """
        return self.TreeIterator( self, node._block.get_child( i, j ) )

    def get_row_bounds( self, node ):
        """Return the cumulative row partition boundaries for a node.

        Parameters
        ----------
        node : TreeIterator
            The node whose row boundaries are queried.

        Returns
        -------
        np.ndarray of uint64
            For an ``"H"`` node, an array of length ``n_row_children + 1`` giving
            cumulative row offsets (starting at 0). For any other node type,
            returns ``[0, n_rows]``.
        """
        self.validate_iterator( node )

        if self.block_type( node ) != "H" :
            n,_ = self.shape( node )
            return np.array( [ 0, n ], dtype=np.uint64 )

        else:
            nchild = self.children_shape( node )[0]
            bounds = np.zeros( nchild+1, dtype=np.uint64 )
            for i in range(nchild):
                bounds[i+1] = bounds[i] + self.shape( self.get_child( node, i, 0 ) )[0]
            return bounds

    def get_col_bounds( self, node ):
        """Return the cumulative column partition boundaries for a node.

        Parameters
        ----------
        node : TreeIterator
            The node whose column boundaries are queried.

        Returns
        -------
        np.ndarray of uint64
            For an ``"H"`` node, an array of length ``n_col_children + 1`` giving
            cumulative column offsets (starting at 0). For any other node type,
            returns ``[0, n_cols]``.
        """
        self.validate_iterator( node )

        if self.block_type( node ) != "H" :
            _,n = self.shape( node )
            return np.array( [ 0, n ], dtype=np.uint64 )

        else:
            nchild = self.children_shape( node )[1]
            bounds = np.zeros( nchild+1, dtype=np.uint64 )
            for i in range(nchild):
                bounds[i+1] = bounds[i] + self.shape( self.get_child( node, 0, i ) )[1]
            return bounds

    def slice( self, node, row_begin, row_end, col_begin, col_end ):
        """Extract a sub-matrix view by walking down the tree.
        Slice limits must fall on block boundaries.

        Descends through hierarchical nodes as long as the requested region
        fits entirely within a single child block. Returns a ``Slice`` object
        anchored at the deepest node that fully contains the region.

        Parameters
        ----------
        node : TreeIterator
            Starting node for the descent.
        row_begin, row_end : int
            Row range of the desired sub-matrix (0-indexed, exclusive end).
        col_begin, col_end : int
            Column range of the desired sub-matrix (0-indexed, exclusive end).

        Returns
        -------
        Slice
            A ``Slice`` object representing the requested sub-matrix region.

        Raises
        ------
        ValueError
            If any of the slice limits are not on a block boundary.
        """
        self.validate_iterator(node)

        # ensure limits are on block boundaries
        nrows, ncols = self.shape(node)
        block_sz = self.min_block_size()
        if not all([ on_block_boundary( block_sz, nrows, v ) for v in [row_begin, row_end] ]) :
            raise ValueError("Row slice limit not on block boundary")
        if not all([ on_block_boundary( block_sz, ncols, v ) for v in [col_begin, col_end] ]) :
            raise ValueError("Col slice limit not on block boundary")

        # find lowest node in tree which contains the whole slice
        fits_in_child = True
        while fits_in_child and self.block_type( node ) == "H" :
            row_bounds = self.get_row_bounds( node )
            col_bounds = self.get_col_bounds( node )

            # find first child intersected by slice
            row_block = np.searchsorted( row_bounds, row_begin, side='right' )-1
            col_block = np.searchsorted( col_bounds, col_begin, side='right' )-1

            fits_in_child = row_end <= row_bounds[row_block+1] and col_end <= col_bounds[col_block+1]

            if fits_in_child :
                row_begin -= row_bounds[row_block]
                row_end -= row_bounds[row_block]
                col_begin -= col_bounds[col_block]
                col_end -= col_bounds[col_block]

                node = self.get_child( node, row_block, col_block )

        return self.Slice( node, row_begin, row_end, col_begin, col_end )
