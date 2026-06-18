

import numpy as np

from .. import hmath

def test_clustering():

	min_block_size = 5
	n_levels = 4
	n_pts = min_block_size * 2**n_levels
	pts = np.random.random((n_pts,3))
	
	for lvl in range(n_levels+1):
		j = lvl % 3
		n_parts = 2**lvl
		part_size = n_pts // n_parts
		
		for i_part in range(n_parts):
			pts[ i_part*part_size:(i_part+1)*part_size, j ] += ( (-1)**i_part )*10*( n_levels - lvl + 2 )

	root, sorted_inds = hmath.clustering.get_cluster_tree( pts, min_block_size )
	cluster_labels = hmath.clustering.get_cluster_labels( root, sorted_inds )
	
	for lvl in range(n_levels+1):
		j = lvl % 3
		n_parts = 2**lvl
		part_size = n_pts // n_parts
		
		assert len(np.unique(cluster_labels[lvl])) == n_parts
		
		for i_part in range(n_parts):
			label = cluster_labels[lvl][ i_part*part_size ]
			assert np.all( cluster_labels[lvl][ i_part*part_size:(i_part+1)*part_size ] == label )



def test_partition_matrix():
	min_block_size = 5
	n_levels = 4
	n_pts = min_block_size * 2**n_levels
	pts = np.random.random((n_pts,3))
	
	for lvl in range(n_levels+1):
		j = lvl % 3
		n_parts = 2**lvl
		part_size = n_pts // n_parts
		
		for i_part in range(n_parts):
			pts[ i_part*part_size:(i_part+1)*part_size, j ] += ( (-1)**i_part )*10*( n_levels - lvl + 2 )

	root, sorted_inds = hmath.clustering.get_cluster_tree( pts, min_block_size )
	
	M = hmath.hMatrix( n_pts, n_pts, min_block_size )
	hmath.clustering.partition_matrix( M, root, root, hmath.clustering.SeparableAdmissibility() )

	# TODO check block types to ensure they are as expected
	
	assert True
	
	
