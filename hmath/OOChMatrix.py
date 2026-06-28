
import numpy as np
from .hMatrixBase import hMatrixBase, TreeIteratorBase, SliceBase

class Slice(SliceBase):
    
    _prohibited_attributes = SliceBase._prohibited_attributes + [
        "insert_leaf_key"
    ]

    def get_leaf_data( self, data_store ):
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
    
    TreeIterator = TreeIteratorBase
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
            if self._connectivity[ node._node_index ] is None :
                mat_ind = self.insert__data_key( key )
                self._connectivity[ node._node_index ] = np.zeros( (1,1), dtype=np.uint64 )
                self._connectivity[ node._node_index ][0,0] = mat_ind
            else:
                key_ind = self._connectivity[node._node_index][0,0]
                self._data_keys[key_ind] = key
        self._types[ node._node_index ] = "Leaf"

    def get_leaf_data_key( self, node ):
        self.validate_iterator(node)
        
        if self.block_type(node) != "Leaf":
            raise ValueError("Requested leaf data from non-Leaf node.")
        
        key_ind = self._connectivity[node._node_index][0,0]
        return self._data_keys[key_ind]

    def get_leaf_data( self, node, data_store ):
        self.validate_iterator(node)
        
        if self.block_type(node) != "Leaf":
            raise ValueError("Requested leaf data from non-Leaf node.")
        
        key = self.get_leaf_data_key( node )
        hmat = data_store.get_local( key )
        
        if hmat.shape() != self.shape( node ) :
            raise ValueError(f"hMatrix's shape {hmat.shape()} does not match node shape {self.shape(node)}")
        
        return hmat