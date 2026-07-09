""" This module contains the basic hierarchical matrix class and supporting functions and structures.
"""

# TODO
# Constructing hMatrices
#    reblockify
#    deep copy
# GEMM
#    check for same basis
#    revise order of low rank products
# Cluster
# Fill
    # ACA
# Distributed and OOC
# More Error checking & catching
    # use correct type of exceptions
# Testing
    # TRSM Uppers are not as accurate
    # Go bigger

import numpy as np
from .hMatrixBase import hMatrixBase, TreeIteratorBase, SliceBase

class Slice(SliceBase) :
    """A sub-matrix view of a hierarchical node.

    This class represents a sliced region (sub-matrix) of a parent hierarchical
    node (either a `TreeIterator` or another `Slice`). It provides the same
    interface as a standard H-matrix node, including shape, dtype, block type,
    and boundary/slicing methods, mapping them to coordinates relative to the slice.

    Parameters
    ----------
    parent_matrix : TreeIterator or Slice
        The parent node or slice from which this sub-matrix is sliced.
    row_begin : int
        The starting row index of this slice relative to the parent.
    row_end : int
        The ending row index of this slice relative to the parent.
    col_begin : int
        The starting column index of this slice relative to the parent.
    col_end : int
        The ending column index of this slice relative to the parent.
    """

    # insert_dense / insert_lowrank mutate the tree and must not be
    # called on a view — use node.get_parent().insert_* instead.
    _prohibited_attributes = SliceBase._prohibited_attributes + [
        "insert_dense",
        "insert_lowrank",
    ]

    def get_dense_data( self ):
        D = self._parent_node.get_dense_data()
        return D[self._row_begin:self._row_end,self._col_begin:self._col_end]

    def get_lowrank_data( self ):
        L,R = self._parent_node.get_lowrank_data()
        return ( L[self._row_begin:self._row_end,:], R[:,self._col_begin:self._col_end] )



class hMatrix(hMatrixBase) :
    """Hierarchical matrix (H-matrix) container.

    Stores a tree of blocks that can be *Zero*, *Dense*, *LowRank* or
    hierarchical (*H*). Supports recursive partitioning, insertion of
    dense/low-rank blocks, and efficient slicing via ``Slice`` objects.
    Designed for large structured matrices where low-rank approximations
    reduce memory and computational cost.

    Block data is stored directly on each :class:`~hMatrixBase.HBlock` node,
    so there is no separate matrix pool to manage.

    Parameters
    ----------
    n_rows, n_cols : int
        Overall dimensions of the matrix.
    min_block_size : int, optional
        Minimum block size for hierarchical partitioning (default 256).
    dtype : np.dtype, optional
        Data type for stored matrices (default ``np.complex128``).
    """
    TreeIterator = TreeIteratorBase
    Slice = Slice

    def __init__( self, n_rows, n_cols, min_block_size=256, dtype=np.complex128 ):
        hMatrixBase.__init__( self, n_rows, n_cols, min_block_size, dtype )

    # ------------------------------------------------------------------
    # Leaf data accessors
    # ------------------------------------------------------------------

    def rank( self, node ):
        btype = self.block_type( node )
        if btype == "Zero" :
            return 0
        elif btype == "LowRank" :
            L, _ = node._block.data
            return L.shape[1]
        else:
            raise ValueError(f"Cannot provide rank of a block of type {btype}")

    def insert_dense( self, node, D=None ):
        """Insert a dense matrix into a hierarchical matrix leaf.

        Parameters
        ----------
        node : TreeIterator
            Iterator pointing to the target leaf node.
        D : ndarray or None, optional
            Dense NumPy array to store in the node. If ``None`` the node type is
            simply changed to ``Dense`` without data.

        Raises
        ------
        ValueError
            If the node currently contains a low-rank block (converted to zero
            before insertion) or if the node is not of type ``Zero`` or ``Dense``.

        Notes
        -----
        If the node holds a low-rank representation, that data is cleared and the
        dense matrix is inserted. The method also validates that the shape of ``D``
        matches the node's shape.
        """
        self.validate_iterator(node)

        btype = self.block_type(node)

        if btype == "LowRank": # converting low rank to dense
            node._block.data = None
            node._block.btype = "Zero"

        elif btype != "Zero" and btype != "Dense" :
            raise ValueError(f"Cannot insert Dense into {btype}")

        if (D is not None) and (D.shape != self.shape( node )) :
            raise ValueError(f"Matrix D's shape {D.shape} does not match node shape {self.shape(node)}")

        node._block.btype = "Dense"
        if D is not None :
            node._block.data = D

    def insert_lowrank( self, node, L=None, R=None ):
        """Insert low-rank factors (L, R) into a hierarchical matrix leaf.

        Parameters
        ----------
        node : TreeIterator
            Iterator pointing to the leaf node where the factors will be stored.
        L, R : ndarray, optional
            Low-rank factor matrices such that the product ``L @ R`` matches the
            node's shape. Both must be provided together; providing only one raises
            a ``ValueError``.

        Raises
        ------
        ValueError
            If the node type is not ``"Zero"`` or ``"LowRank"``, if only one of
            the factors is supplied, or if the shapes of ``L`` and ``R`` are
            incompatible with the node's dimensions.
        """
        self.validate_iterator( node )

        btype = self.block_type( node )

        if btype != "Zero" and btype != "LowRank" :
            raise ValueError(f"Cannot insert LowRank into {btype}")

        if (L is None) ^ (R is None) :
            raise ValueError("Must insert both low rank factors")

        if L is not None :
            L_shape = L.shape
            R_shape = R.shape
            node_shape = self.shape( node )
            if L_shape[0] != node_shape[0] or R_shape[1] != node_shape[1] or L_shape[1] != R_shape[0]:
                raise ValueError(f"Matrix product L{L_shape} R{R_shape}, is invalid for node with shape {node_shape}")

        node._block.btype = "LowRank"
        if L is not None :
            node._block.data = (L, R)

    def get_dense_data( self, node ):
        """Retrieve the dense NumPy matrix stored in a leaf node.

        Parameters
        ----------
        node : TreeIterator
            Iterator pointing to a leaf node of type ``"Dense"``.

        Returns
        -------
        np.ndarray
            The dense matrix associated with the node.

        Raises
        ------
        ValueError
            If the node is not of type ``"Dense"``.
        """
        if self.block_type(node) != "Dense":
            raise ValueError("Requested dense data from non-Dense node.")
        return node._block.data

    def get_lowrank_data( self, node ):
        """Retrieve the NumPy low rank factor matrices stored in a leaf node.

        Parameters
        ----------
        node : TreeIterator
            Iterator pointing to a leaf node of type ``"LowRank"``.

        Returns
        -------
        L, R : np.ndarray
            The low rank factor matrices in the product ``L @ R`` associated
            with the node.

        Raises
        ------
        ValueError
            If the node is not of type ``"LowRank"``.
        """
        if self.block_type( node ) != "LowRank" :
            raise ValueError("Requested low rank data from non-LowRank node.")
        return node._block.data
