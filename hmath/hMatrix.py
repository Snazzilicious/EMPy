""" This module contains the basic hierarchical matrix class and supporting functions and strucutres.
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


class TreeIterator(TreeIteratorBase):
    """TreeIterator for hMatrix with data access methods.
    
    Extends TreeIteratorBase with hMatrix-specific methods for accessing
    and manipulating dense and low-rank data.
    """
    
    def get_dense_data(self):
        """Retrieve the dense NumPy matrix stored in this leaf node.

        Returns
        -------
        np.ndarray
            The dense matrix associated with this node.

        Raises
        ------
        ValueError
            If the node is not of type "Dense".
        """
        return self._parent_matrix.get_dense_data(self)
    
    def get_lowrank_data(self):
        """Retrieve the NumPy low rank factor matrices stored in this leaf node.

        Returns
        -------
        L, R : np.ndarray
            The low rank factor matrices in the product ``L @ R`` associated with this node.

        Raises
        ------
        ValueError
            If the node is not of type "LowRank".
        """
        return self._parent_matrix.get_lowrank_data(self)
    
    def insert_dense(self, D=None):
        """Insert a dense matrix into this hierarchical matrix leaf.

        Parameters
        ----------
        D : ndarray or None, optional
            Dense NumPy array to store in the node. If ``None`` the node type is
            simply changed to ``Dense`` without data.

        Raises
        ------
        ValueError
            If the node currently contains a low‑rank block (converted to zero
            before insertion) or if the node is not of type ``Zero`` or ``Dense``.
        """
        return self._parent_matrix.insert_dense(self, D)
    
    def insert_lowrank(self, L=None, R=None):
        """Insert low‑rank factors (L, R) into this hierarchical matrix leaf.

        Parameters
        ----------
        L, R : ndarray, optional
            Low‑rank factor matrices such that the product ``L @ R`` matches the node's shape.
            Both must be provided together; providing only one raises a ``ValueError``.

        Raises
        ------
        ValueError
            If the node type is not "Zero" or "LowRank", if only one of the factors is supplied,
            or if the shapes of ``L`` and ``R`` are incompatible with the node's dimensions.
        """
        return self._parent_matrix.insert_lowrank(self, L, R)
    
    def rank(self):
        """Get rank of low-rank block.
        
        Returns
        -------
        int
            The rank of the low-rank representation (0 for Zero blocks).
            
        Raises
        ------
        ValueError
            If called on a Dense or H block.
        """
        return self._parent_matrix.rank(self)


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
    
    Notes
    -----
    Slices cannot be partitioned or have data inserted directly. These operations
    are only supported on full nodes (TreeIterator objects).
    """
    
    def get_dense_data( self ):
        """Get dense data for this slice region.
        
        Returns
        -------
        np.ndarray
            The dense matrix data for this slice region.
        """
        D = self._parent_node.get_dense_data()
        return D[self._row_begin:self._row_end,self._col_begin:self._col_end]
    
    def get_lowrank_data( self ):
        """Get low-rank factors for this slice region.
        
        Returns
        -------
        L, R : np.ndarray
            The low-rank factor matrices sliced to this region.
        """
        L,R = self._parent_node.get_lowrank_data()
        return ( L[self._row_begin:self._row_end,:], R[:,self._col_begin:self._col_end] )
    
    def rank( self ):
        """Get rank of low-rank block.
        
        Returns
        -------
        int
            The rank of the low-rank representation.
        """
        return self._parent_node.rank()



class hMatrix(hMatrixBase) :
    """Hierarchical matrix (H‑matrix) container.

    Stores a tree of blocks that can be *Zero*, *Dense*, *LowRank* or hierarchical (*H*).
    Supports recursive partitioning, insertion of dense/low‑rank blocks, and
    efficient slicing via ``Slice`` objects. Designed for large structured matrices
    where low‑rank approximations reduce memory and computational cost.

    Parameters
    ----------
    n_rows, n_cols : int
        Overall dimensions of the matrix.
    min_block_size : int, optional
        Minimum block size for hierarchical partitioning (default 256).
    dtype : np.dtype, optional
        Data type for stored matrices (default ``np.complex128``).
    """
    TreeIterator = TreeIterator
    Slice = Slice

    def __init__( self, n_rows, n_cols, min_block_size=256, dtype=np.complex128 ):
        hMatrixBase.__init__( self, n_rows, n_cols, min_block_size, dtype )
    
    def rank( self, node ):
        btype = self.block_type( node )
        if btype == "Zero" :
            return 0
        elif btype == "LowRank" :
            L,_ = self.get_lowrank_data( node )
            return L.shape[1]
        else:
            raise ValueError(f"Cannot provide rank of a block of type {btype}")
    
    def insert_dense(self, node, D=None):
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
            If the node currently contains a low‑rank block (converted to zero
            before insertion) or if the node is not of type ``Zero`` or ``Dense``.

        Notes
        -----
        If the node holds a low‑rank representation, that data is removed and the
        dense matrix is inserted. The method also validates that the shape of ``D``
        matches the node's shape.
        """
        self.validate_iterator(node)

        btype = self.block_type(node)

        if btype == "LowRank": # for converting low rank to dense
            self._remove_object( self._connectivity[ node._node_index ][0,0] )
            self._remove_object( self._connectivity[ node._node_index ][0,1] )
            self._connectivity[ node._node_index ] = None
            self._types[ node._node_index ] = "Zero"
        
        elif btype != "Zero" and btype != "Dense" :
            raise ValueError(f"Cannot insert Dense into {btype}")
            
        if D is not None :
            if D.shape != self.shape( node ) :
                raise ValueError(f"Matrix D's shape {D.shape} does not match node shape {self.shape(node)}")
            if D.dtype != self._dtype :
                raise ValueError(f"cannot insert matrix of type {D.dtype} into hMatrix of type {self._dtype}")
            
            if self._connectivity[ node._node_index ] is not None :
                mat_ind = self._connectivity[node._node_index][0,0]
                self._remove_object( mat_ind )
            mat_ind = self._insert_object( D )
            self._connectivity[ node._node_index ] = np.zeros( (1,1), dtype=np.uint64 )
            self._connectivity[ node._node_index ][0,0] = mat_ind
            
        self._types[ node._node_index ] = "Dense"
    
    def insert_lowrank( self, node, L=None, R=None ):
        """Insert low‑rank factors (L, R) into a hierarchical matrix leaf.

        Parameters
        ----------
        node : TreeIterator
            Iterator pointing to the leaf node where the factors will be stored.
        L, R : ndarray, optional
            Low‑rank factor matrices such that the product ``L @ R`` matches the node's shape.
            Both must be provided together; providing only one raises a ``ValueError``.

        Raises
        ------
        ValueError
            If the node type is not "Zero" or "LowRank", if only one of the factors is supplied,
            or if the shapes of ``L`` and ``R`` are incompatible with the node's dimensions.

        Notes
        -----
        The method validates the iterator, checks compatibility, and stores the
        factors in the internal ``_matrices`` pool, updating the node's type to "LowRank".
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
            
            if L.dtype != self._dtype :
                raise ValueError(f"cannot insert matrix of type {L.dtype} into hMatrix of type {self._dtype}")
            if R.dtype != self._dtype :
                raise ValueError(f"cannot insert matrix of type {R.dtype} into hMatrix of type {self._dtype}")
        
            if self._connectivity[ node._node_index ] is not None :
                L_ind = self._connectivity[node._node_index][0,0]
                R_ind = self._connectivity[node._node_index][0,1]
                self._remove_object( L_ind )
                self._remove_object( R_ind )
            L_ind = self._insert_object( L )
            R_ind = self._insert_object( R )
            self._connectivity[ node._node_index ] = np.zeros( (1,2), dtype=np.uint64 )
            self._connectivity[ node._node_index ][0,:] = [L_ind,R_ind]

        self._types[ node._node_index ] = "LowRank"
            
    def get_dense_data(self, node):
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
        mat_ind = self._connectivity[node._node_index][0,0]
        return self._get_object( mat_ind )
        
    def get_lowrank_data( self, node ):
        """Retrieve the NumPy low rank factor matrices stored in a leaf node.

        Parameters
        ----------
        node : TreeIterator
            Iterator pointing to a leaf node of type ``"LowRank"``.

        Returns
        -------
        L, R : np.ndarray
            The low rank factor matrices in the product ``L @ R`` associated with the node.

        Raises
        ------
        ValueError
            If the node is not of type ``"LowRank"``.
        """
        if self.block_type( node ) != "LowRank" :
            raise ValueError("Requested low rank data from non-LowRank node.")
            
        L_ind = self._connectivity[node._node_index][0,0]
        R_ind = self._connectivity[node._node_index][0,1]
        return ( self._get_object(L_ind), self._get_object(R_ind) )





