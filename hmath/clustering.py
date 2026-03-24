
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
from .hMatrix import block_index, block_begin, block_size, num_blocks

def get_cluster_tree( pts, min_block_size=256 ):

	n_pts = len(pts)
	sorted_inds = np.arange(n_pts)
	root = ClusterTreeNode( 0, n_pts, sorted_inds, pts )
	range_queue = [ root ]

	while len(range_queue) > 0:
		node = range_queue.pop(0)
		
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
		range_queue.extend([ child for child in node.children if num_blocks( min_block_size, child.n_members ) > 1 ])

	return root, sorted_inds


def get_cluster_labels( root, sorted_inds ):
	node_stack=[root]
	cluster_labels=[]
	while len(node_stack) > 0:
		cluster_labels.append( -np.ones( len(sorted_inds), dtype=np.int64 ) )
		new_node_stack = []
		for i,node in enumerate(node_stack):
			cluster_labels[-1][sorted_inds[node.begin:node.end]] = i
			if node.children is not None:
				new_node_stack.extend(node.children)
		
		node_stack=new_node_stack
	
	return cluster_labels


def partition_matrix( pts, max_diam_over_dist=1.0, min_block_size=256 ):
	root, sorted_inds = get_cluster_tree( pts, min_block_size )

	return A, sorted_inds
