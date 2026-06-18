
import numpy as np

from .. import IPO
from .. import Mesh
from .. import hmath

def test_ipo_admissibility_1():
	mesh = Mesh.load_by_extension( "meshes/tooth.vtk" )
	
	min_block_size = 256
	centroids = Mesh.get_centroids( mesh.vertices, mesh.tris )
	
	root, sorted_inds = hmath.clustering.get_cluster_tree( centroids, min_block_size )
	
	mesh.tris = mesh.tris[sorted_inds]
	centroids = centroids[sorted_inds]
	normals, _,_,_ = Mesh.tri_basis_areas( mesh.vertices, mesh.tris )
	
	ipo_adm = IPO.IPO_Admissibility( centroids=centroids, normals=normals )
	
	n_pts = len(centroids)
	M = hmath.hMatrix( n_pts, n_pts, min_block_size )
	hmath.clustering.partition_matrix( M, root, root, ipo_adm )
	
	assert True

def test_ipo_admissibility_2():
	n_pts = 20
	
	centroids = np.zeros(( n_pts, 3 ))
	centroids[:n_pts//2,0] = np.random.random(n_pts//2)
	centroids[n_pts//2:,1] = np.random.random(n_pts//2)
	
	normals = np.zeros(( n_pts, 3 ))
	normals[:n_pts//2,1] = 1.0
	normals[n_pts//2:,0] = 1.0
	
	ipo_adm = IPO.IPO_Admissibility( centroids=centroids, normals=normals )
	
	# TODO come up with set of points and normals so that can test block types are assigned correctly
	
	assert True
