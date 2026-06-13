import numpy as np
from ..hmath.hMatrix_fill import fill_ACA, NumpyWrapper
from .. import EM
from .. import MOM
from .. import Mesh
from .. import hmath

def test_ACA():
	# Get matrix to compress (low rank matrix)
	np.random.seed(42)
	m, n = 100, 100
	rank = 5
	L_true = 2*np.random.random((m, rank))-1
	R_true = 2*np.random.random((rank, n))-1
	A_dense = L_true @ R_true
	
	# wrap in NumpyWrapper
	A_wrapped = NumpyWrapper(A_dense)
	
	# Call fill_ACA
	L, R = fill_ACA(A_wrapped, max_rank=10, tol=1e-5)
	
	# ensure L @ R approximately equals original matrix
	A_approx = L @ R
	np.testing.assert_allclose(A_approx, A_dense, rtol=1e-5, atol=1e-8)


def test_hMatrix_fill():
	# set frequency
	freq = 400e6
	w = EM.omega_from_Hz( freq )
	k = EM.k_from_omega( w )

	# load test mesh
	mesh = Mesh.load_by_extension( "meshes/Cylinder.vtk" )
	normals, v1s,v2s, areas = Mesh.tri_basis_areas( mesh.vertices, mesh.tris )
	centroids = Mesh.get_centroids( mesh.vertices, mesh.tris )
	n_faces = mesh.num_tris

	# basis functions
	basis = np.vstack(( v1s, v2s ))
	normals = np.vstack(( normals, normals ))

	# integration pts and wts
	pts = np.concatenate(( centroids, centroids ))
	wts = np.concatenate(( areas, areas ))

	# cluster tree
	block_size = 256
	root, sorted_inds = hmath.clustering.get_cluster_tree( pts, block_size )

	# sort unknowns
	basis = basis[sorted_inds]
	normals = normals[sorted_inds]
	pts = pts[sorted_inds]
	wts = wts[sorted_inds]
	
	# Make matrix
	admissibility = hmath.clustering.SeparableAdmissibility( max_diam_over_dist=0.5 )
	M = hmath.hMatrix( len(basis), len(basis), block_size )
	hmath.clustering.partition_matrix( M, root, root, admissibility )

	# get filler
	filler = MOM.MFIEBasicMatrixFiller( k, basis, pts, wts, normals )

	# fill matrix
	hmath.fill( M, filler, tol=1e-9 )

	tru_M = filler()
	dense_M = hmath.todense(M)

	# np.testing.assert_allclose(dense_M, tru_M, rtol=1e-5, atol=1e-5)
	assert np.isclose( np.linalg.norm( tru_M - dense_M ) / np.linalg.norm( tru_M ), 0, atol=1e-5 )
