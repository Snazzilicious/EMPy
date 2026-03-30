

from .. import IPO
from .. import Mesh
from .. import hmath

def test_ipo_admissibility():
	vertices, faces, _, _ = Mesh.load_by_extension( "meshes/tooth.vtk" )
	
	min_block_size = 256
	centroids = Mesh.get_centroids( vertices, faces )
	
	root, sorted_inds = hmath.clustering.get_cluster_tree( centroids, min_block_size )
	
	faces = faces[sorted_inds]
	centroids = centroids[sorted_inds]
	normals, _,_,_ = Mesh.local_basis_areas( vertices, faces )
	
	ipo_adm = IPO.IPO_Admissibility( centroids, normals )
	
	n_pts = len(centroids)
	M = hmath.hMatrix( n_pts, n_pts, min_block_size )
	hmath.clustering.partition_matrix( M, root, root, ipo_adm )
	
	assert True
