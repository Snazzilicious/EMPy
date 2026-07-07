
import numpy as np

""" Make cluster tree """
class ClusterTreeNode:
    def __init__( self, begin_ind, end_ind, sorted_inds, pts ):
        self.children = None
        
        self.begin = begin_ind
        self.end = end_ind
        
        self.center = np.mean( pts[sorted_inds[self.begin:self.end]], axis=0 )
        self.R = np.max( np.linalg.norm( pts[sorted_inds[self.begin:self.end]] - self.center, axis=1 ) )
    
    @property
    def n_members(self):
        return self.end - self.begin

from sklearn.decomposition import PCA
from .hMatrixBase import block_index, block_begin, block_size, num_blocks

def get_cluster_tree( pts, min_block_size=256 ):

    n_pts = len(pts)
    sorted_inds = np.arange(n_pts)
    root = ClusterTreeNode( 0, n_pts, sorted_inds, pts )
    queue = [ root ]

    while len(queue) > 0:
        node = queue.pop(0)
        
        # Group spatially
        positions = PCA( 1 ).fit_transform( pts[ sorted_inds[ node.begin:node.end ] ] ).reshape(-1)
        reorder = np.argsort( positions )
        positions = positions[ reorder ]
        sorted_inds[ node.begin:node.end ] = sorted_inds[ node.begin:node.end ][ reorder ]
        
        # Split on block boundary as close to halfway point as possible
        mid_pos = (positions[0]+positions[-1])/2
        partition_ind = np.searchsorted( positions, mid_pos )
        partition_block_index = block_index( min_block_size, node.n_members, partition_ind )
        parition_block_begin = block_begin( min_block_size, node.n_members, partition_block_index )
        parition_block_end = parition_block_begin + block_size( min_block_size, node.n_members, partition_block_index )
        if partition_ind < node.n_members / 2:
            final_partition_ind = parition_block_end
        else:
            final_partition_ind = parition_block_begin
        final_partition_ind += node.begin
        
        node.children = [ ClusterTreeNode( node.begin, final_partition_ind, sorted_inds, pts ),
                            ClusterTreeNode( final_partition_ind, node.end, sorted_inds, pts ) ]
        
        # push children onto a queue
        queue.extend([ child for child in node.children if num_blocks( min_block_size, child.n_members ) > 1 ])

    return root, sorted_inds


def get_cluster_labels( root, sorted_inds ):
    queue=[root]
    cluster_labels=[]
    while len(queue) > 0:
        cluster_labels.append( -np.ones( len(sorted_inds), dtype=np.int64 ) )
        new_queue = []
        for i,node in enumerate(queue):
            cluster_labels[-1][sorted_inds[node.begin:node.end]] = i
            if node.children is not None:
                new_queue.extend(node.children)
        
        queue=new_queue
    
    return cluster_labels


class DenseAdmissibility :
    type_string = "Dense"
    
    def __init__( self ):
        pass
    
    def from_dict( d ):
        return DenseAdmissibility()
        
    def to_dict( self ):
        return {
            "type" : self.type_string
        }
    
    def __call__( self, set1, set2 ):
        return "H"

class SeparableAdmissibility :
    type_string = "ACA"
    __slots__ = ["max_diam_over_dist"]
    
    def __init__( self, max_diam_over_dist=1.0 ):
        self.max_diam_over_dist = max_diam_over_dist
    
    @classmethod
    def from_dict( cls, d ):
        """
        Creates and returns an instance of the class from a dictionary.
        
        Arguments:
            d : dict containing valid class arguments
        
        Returns:
            Instance of the class
        """
        argsdict = { key : d[key] for key in cls.__slots__ if key in d }
        return cls( **argsdict )
        
    def to_dict( self ):
        return {
            "type" : self.type_string,
            "max_diam_over_dist" : self.max_diam_over_dist
        }
    
    def __call__( self, set1, set2 ):
        dist = np.linalg.norm( set1.center - set2.center ) - set1.R - set2.R
        dist = max( dist, 0.0 )
        diam = 2*max( set1.R, set2.R )
        
        if diam < self.max_diam_over_dist * dist :
            return "LowRank"
        else:
            return "H"
        


def partition_matrix( hMat, row_cluster_tree_root, col_cluster_tree_root, admissibility_function ):

    queue = [( hMat[:,:], row_cluster_tree_root, col_cluster_tree_root )]
    
    while len(queue) > 0:
        
        a, rows, cols = queue.pop(0)
        
        block_type = admissibility_function( rows, cols )
        
        if block_type == "Dense" :
            a.get_parent().insert_dense()
        elif block_type == "LowRank" :
            a.get_parent().insert_lowrank()
        elif block_type == "Zero" :
            pass
        elif block_type == "H":
            if rows.children is None and cols.children is None:
                a.get_parent().insert_dense()
                continue
            elif rows.children is None and cols.children is not None :
                row_children = [rows]
                col_children = cols.children
            elif rows.children is not None and cols.children is None:
                row_children = rows.children
                col_children = [cols]
            else:
                row_children = rows.children
                col_children = cols.children
            
            # parition a
            row_parts = [ child.begin - rows.begin for child in row_children ]
            col_parts = [ child.begin - cols.begin for child in col_children ]
            a.get_parent().partition( row_parts, col_parts )
            
            # push new partitions onto queue
            for row_child in row_children:
                for col_child in col_children:
                
                    # Node begin & end are global, but slicing is local
                    row_begin = row_child.begin - rows.begin
                    row_end = row_child.end - rows.begin
                    col_begin = col_child.begin - cols.begin
                    col_end = col_child.end - cols.begin

                    new_a = a[ row_begin:row_end, col_begin:col_end ]
                    
                    queue.append(( new_a, row_child, col_child ))
        else:
            raise ValueError(f"Invalid block type returned by admissibility function: {block_type}")

    return hMat















