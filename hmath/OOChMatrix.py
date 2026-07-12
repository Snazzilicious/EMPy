
import numpy as np
from .hMatrixBase import hMatrixBase, TreeIteratorBase, SliceBase


class TreeIterator(TreeIteratorBase):
    """TreeIterator for OOChMatrix with out-of-core data access methods.
    
    Extends TreeIteratorBase with OOChMatrix-specific methods for accessing
    leaf data keys and retrieving data from the data store.
    """
    
    def get_leaf_data_key(self):
        """Get the data key for this leaf node.
        
        Returns
        -------
        str
            The key used to access this node's data in the store.
            
        Raises
        ------
        ValueError
            If the node is not of type "Leaf".
        """
        return self._parent_matrix.get_leaf_data_key(self)
    
    def get_leaf_data(self, data_store):
        """Get leaf data for this node from the data store.
        
        Parameters
        ----------
        data_store : DataStore
            The data store containing the matrix data.
            
        Returns
        -------
        hMatrix
            The hierarchical matrix data for this node.
            
        Raises
        ------
        ValueError
            If the node is not of type "Leaf".
        """
        return self._parent_matrix.get_leaf_data(self, data_store)
    
    def insert_leaf_key(self, key=None):
        """Insert a leaf key into this node.
        
        Parameters
        ----------
        key : str, optional
            The key to associate with this leaf node's data.
            
        Raises
        ------
        ValueError
            If the node type is not "Zero" or "Leaf".
        """
        return self._parent_matrix.insert_leaf_key(self, key)


class Slice(SliceBase):
    """A sub-matrix view of an out-of-core hierarchical node.
    
    This class represents a sliced region of a parent OOC hierarchical node.
    Unlike in-memory slices, data access requires the data_store parameter.
    
    Notes
    -----
    Slices cannot have leaf keys inserted. These operations are only supported
    on full nodes (TreeIterator objects).
    """
    
    def get_leaf_data_key(self):
        """Get the data key for this leaf node.
        
        Returns
        -------
        str
            The key used to access this node's data in the store.
            
        Raises
        ------
        ValueError
            If the node is not of type "Leaf".
        """
        return self._parent_node.get_leaf_data_key()

    def get_leaf_data( self, data_store ):
        """Get leaf data for this slice region from the data store.
        
        Parameters
        ----------
        data_store : DataStore
            The data store containing the matrix data.
            
        Returns
        -------
        hMatrix
            The hierarchical matrix data for this slice region.
        """
        hmat = self._parent_node.get_leaf_data( data_store )
        return hmat[self._row_begin:self._row_end,self._col_begin:self._col_end]


# Assuming this is identical on all processes

# dhMatrix stores all of its data in a key-value store
	# should assume all operations are collective
	# should be able to generate key names
	# gets & puts should support multiple keys
		# can use some sort of future mechanism to queue operations
		# can do all of the io during the synchronize/progress call
	# should support resizing values
    
class OOChMatrix(hMatrixBase):
    
    TreeIterator = TreeIterator
    Slice = Slice

    def __init__( self, n_rows, n_cols, min_block_size=256, dtype=np.complex128 ):
        hMatrixBase.__init__( self, n_rows, n_cols, min_block_size, dtype )

        self._data_keys = []
        self._free_key_inds = []
    
    def insert_leaf_key(self, node, key=None):
        self.validate_iterator(node)
        btype = self.block_type(node)
        
        if btype != "Zero" and btype != "Leaf":
            raise ValueError(f"Cannot insert Leaf into {btype}")
        
        if key is not None:
            if self._connectivity[ node._node_index ] is not None :
                key_ind = self._connectivity[node._node_index][0,0]
                self._remove_object( key_ind )
            mat_ind = self._insert_object( key )
            self._connectivity[ node._node_index ] = np.zeros( (1,1), dtype=np.uint64 )
            self._connectivity[ node._node_index ][0,0] = mat_ind
        self._types[ node._node_index ] = "Leaf"

    def get_leaf_data_key( self, node ):
        self.validate_iterator(node)
        
        if self.block_type(node) != "Leaf":
            raise ValueError("Requested leaf data from non-Leaf node.")
        
        key_ind = self._connectivity[node._node_index][0,0]
        return self._get_object( key_ind )

    def get_leaf_data( self, node, data_store ):
        self.validate_iterator(node)
        
        if self.block_type(node) != "Leaf":
            raise ValueError("Requested leaf data from non-Leaf node.")
        
        key = self.get_leaf_data_key( node )
        hmat = data_store.get_local( key )
        
        if hmat.shape() != self.shape( node ) :
            raise ValueError(f"hMatrix's shape {hmat.shape()} does not match node shape {self.shape(node)}")
        
        return hmat