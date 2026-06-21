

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


class MockClusterNode:
	"""A lightweight mock representing a cluster tree node."""
	def __init__(self, center, R):
		self.center = np.array(center)
		self.R = R


def test_separable_admissibility_init():
	# Test default initialization
	adm = hmath.clustering.SeparableAdmissibility()
	assert adm.max_diam_over_dist == 1.0
	assert adm.type_string == "ACA"

	# Test custom initialization
	adm_custom = hmath.clustering.SeparableAdmissibility(max_diam_over_dist=0.5)
	assert adm_custom.max_diam_over_dist == 0.5


def test_separable_admissibility_serialization():
	adm = hmath.clustering.SeparableAdmissibility(max_diam_over_dist=0.75)
	
	# Verify serialization
	d = adm.to_dict()
	assert d == {
		"type": "ACA",
		"max_diam_over_dist": 0.75
	}

	# Verify deserialization
	adm_from = hmath.clustering.SeparableAdmissibility.from_dict(d)
	assert isinstance(adm_from, hmath.clustering.SeparableAdmissibility)
	assert adm_from.max_diam_over_dist == 0.75


def test_separable_admissibility_call():
	# Setup admissibility object with threshold = 1.0
	adm = hmath.clustering.SeparableAdmissibility(max_diam_over_dist=1.0)

	# 1. LowRank Case (Well-separated)
	# dist = 10 - 1 - 1 = 8.0, diam = 2.0 -> diam < 1.0 * dist -> "LowRank"
	node1 = MockClusterNode([0.0, 0.0, 0.0], 1.0)
	node2 = MockClusterNode([10.0, 0.0, 0.0], 1.0)
	assert adm(node1, node2) == "LowRank"

	# 2. H Case (Close / boundary touch)
	# dist = 4 - 2 - 2 = 0.0, diam = 4.0 -> diam < 0.0 -> "H"
	node3 = MockClusterNode([0.0, 0.0, 0.0], 2.0)
	node4 = MockClusterNode([4.0, 0.0, 0.0], 2.0)
	assert adm(node3, node4) == "H"

	# 3. H Case (Overlapping)
	# dist = max(2 - 3 - 3, 0) = 0.0, diam = 6.0 -> "H"
	node5 = MockClusterNode([0.0, 0.0, 0.0], 3.0)
	node6 = MockClusterNode([2.0, 0.0, 0.0], 3.0)
	assert adm(node5, node6) == "H"

	# 4. Parameter Sensitivity
	# dist = 5 - 1 - 1 = 3.0, diam = 2.0
	node7 = MockClusterNode([0.0, 0.0, 0.0], 1.0)
	node8 = MockClusterNode([5.0, 0.0, 0.0], 1.0)
	
	# Threshold 0.5: diam (2.0) < 0.5 * 3.0 (1.5) -> False -> "H"
	adm_strict = hmath.clustering.SeparableAdmissibility(max_diam_over_dist=0.5)
	assert adm_strict(node7, node8) == "H"
	
	# Threshold 1.0: diam (2.0) < 1.0 * 3.0 (3.0) -> True -> "LowRank"
	assert adm(node7, node8) == "LowRank"


from .. import IPO

class MockIPOClusterNode:
	"""A lightweight mock representing a cluster tree node for IPO admissibility."""
	def __init__(self, begin, end, center, R):
		self.begin = begin
		self.end = end
		self.center = np.array(center)
		self.R = R


def test_ipo_admissibility_init_and_geometry():
	# Test initialization
	adm = IPO.IPO_Admissibility()
	assert adm.type_string == "IPO"
	assert adm.tol == 0.1
	assert adm.centroids is None
	assert adm.normals is None

	# Test set_geometry
	centroids = np.array([[1.0, 2.0, 3.0]])
	normals = np.array([[0.0, 0.0, 1.0]])
	adm.set_geometry(centroids, normals)
	assert np.array_equal(adm.centroids, centroids)
	assert np.array_equal(adm.normals, normals)


def test_ipo_admissibility_serialization():
	adm = IPO.IPO_Admissibility(tol=0.2, max_diam_over_dist=0.5)
	
	# Test to_dict
	d = adm.to_dict()
	assert d == {
		"type": "IPO",
		"tol": 0.2,
		"max_diam_over_dist": 0.5
	}

	# Test from_dict
	adm_from = IPO.IPO_Admissibility.from_dict(d)
	assert isinstance(adm_from, IPO.IPO_Admissibility)
	assert adm_from.tol == 0.2
	assert adm_from.low_rank_checker.max_diam_over_dist == 0.5


def test_ipo_admissibility_call():
	# Define test geometries
	centroids = np.array([
		[10.0, 1.0, 0.0],  # index 0: facing origin (normal is [-1, 0, 0])
		[10.0, 1.0, 0.0],  # index 1: facing away (normal is [1, 0, 0])
		[10.0, 0.0, 0.0],  # index 2: perpendicular/tangent (normal is [0, 1, 0])
		[2.0, 0.0, 0.0]    # index 3: inside target cluster R=5.0
	])
	normals = np.array([
		[-1.0, 0.0, 0.0],
		[1.0, 0.0, 0.0],
		[0.0, 1.0, 0.0],
		[-1.0, 0.0, 0.0]
	])

	adm = IPO.IPO_Admissibility(centroids=centroids, normals=normals, tol=0.1, max_diam_over_dist=1.0)
	target = MockIPOClusterNode(begin=0, end=0, center=[0.0, 0.0, 0.0], R=1.0)

	# 1. All Visible & Separable -> "LowRank"
	# Source index 0 points directly towards target
	rows_visible = MockIPOClusterNode(begin=0, end=1, center=[10.0, 1.0, 0.0], R=1.0)
	assert adm(rows_visible, target) == "LowRank"

	# 2. All Visible but Non-Separable -> "H"
	# Set high low_rank stringency to reject separability
	adm_strict = IPO.IPO_Admissibility(centroids=centroids, normals=normals, tol=0.1, max_diam_over_dist=0.01)
	assert adm_strict(rows_visible, target) == "H"

	# 3. None Visible -> "Zero"
	# Source index 1 points directly away from target
	rows_invisible = MockIPOClusterNode(begin=1, end=2, center=[10.0, 1.0, 0.0], R=1.0)
	assert adm(rows_invisible, target) == "Zero"

	# 4. Partially Visible / Indeterminate -> "H"
	# Source index 2 is orthogonal to vector to target center, sphere crosses tangent plane
	rows_partial = MockIPOClusterNode(begin=2, end=3, center=[10.0, 0.0, 0.0], R=1.0)
	# Using target with larger radius to guarantee partial visibility
	target_large = MockIPOClusterNode(begin=0, end=0, center=[0.0, 0.0, 0.0], R=2.0)
	assert adm(rows_partial, target_large) == "H"

	# 5. Inside Target -> "H"
	# Source index 3 is at distance 2.0, target_large has R=5.0
	rows_inside = MockIPOClusterNode(begin=3, end=4, center=[2.0, 0.0, 0.0], R=1.0)
	target_giant = MockIPOClusterNode(begin=0, end=0, center=[0.0, 0.0, 0.0], R=5.0)
	assert adm(rows_inside, target_giant) == "H"

