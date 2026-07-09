
import numpy as np
from .hMatrixBase import hMatrixBase, TreeIteratorBase, SliceBase

class Slice(SliceBase):
    """A sub-matrix view of an OOChMatrix node.

    Extends :class:`~hMatrixBase.SliceBase` to add OOC-aware leaf data retrieval.
    Mutation methods (``insert_leaf_key``) are prohibited on slices.
    """

    _prohibited_attributes = SliceBase._prohibited_attributes + [
        "insert_leaf_key",
    ]

    def get_leaf_data( self, data_store ):
        hmat = self._parent_node.get_leaf_data( data_store )
        return hmat[self._row_begin:self._row_end,self._col_begin:self._col_end]


# Assuming this is identical on all processes

# OOChMatrix stores all of its data in a key-value store
#   should assume all operations are collective
#   should be able to generate key names
#   gets & puts should support multiple keys
#       can use some sort of future mechanism to queue operations
#       can do all of the io during the synchronize/progress call
#   should support resizing values

class OOChMatrix(hMatrixBase):
    """Out-of-core hierarchical matrix.

    The tree structure is identical to :class:`~hMatrix.hMatrix`, but leaf
    blocks do not store their data in-memory. Instead each leaf holds an
    opaque *key* (stored on :attr:`~hMatrixBase.HBlock.data`) that can be
    used to retrieve an :class:`~hMatrix.hMatrix` from an external
    ``data_store``.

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
    # Leaf key management
    # ------------------------------------------------------------------

    def insert_leaf_key( self, node, key=None ):
        """Register an OOC leaf block at *node* with the given *key*.

        Parameters
        ----------
        node : TreeIterator
            Iterator pointing to a ``"Zero"`` or ``"Leaf"`` block.
        key : object, optional
            Opaque key for the data store. If ``None`` the block type is
            changed to ``"Leaf"`` without recording a key.

        Raises
        ------
        ValueError
            If the node is not of type ``"Zero"`` or ``"Leaf"``.
        """
        self.validate_iterator(node)
        btype = self.block_type(node)

        if btype != "Zero" and btype != "Leaf":
            raise ValueError(f"Cannot insert Leaf into {btype}")

        node._block.btype = "Leaf"
        if key is not None:
            node._block.data = key

    def get_leaf_data_key( self, node ):
        """Return the data-store key stored at a ``"Leaf"`` node.

        Parameters
        ----------
        node : TreeIterator

        Returns
        -------
        object
            The opaque key previously set by :meth:`insert_leaf_key`.

        Raises
        ------
        ValueError
            If the node is not of type ``"Leaf"``.
        """
        self.validate_iterator(node)

        if self.block_type(node) != "Leaf":
            raise ValueError("Requested leaf data from non-Leaf node.")

        return node._block.data

    def get_leaf_data( self, node, data_store ):
        """Retrieve the :class:`~hMatrix.hMatrix` for a ``"Leaf"`` node from *data_store*.

        Parameters
        ----------
        node : TreeIterator
        data_store : object
            External store supporting ``get_local(key) -> hMatrix``.

        Returns
        -------
        hMatrix

        Raises
        ------
        ValueError
            If the node is not of type ``"Leaf"``, or if the retrieved
            matrix's shape does not match the node's shape.
        """
        self.validate_iterator(node)

        if self.block_type(node) != "Leaf":
            raise ValueError("Requested leaf data from non-Leaf node.")

        key = node._block.data
        hmat = data_store.get_local( key )

        if hmat.shape() != self.shape( node ) :
            raise ValueError(f"hMatrix's shape {hmat.shape()} does not match node shape {self.shape(node)}")

        return hmat