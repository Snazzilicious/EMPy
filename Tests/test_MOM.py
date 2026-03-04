
import numpy as np

from .. import MOM
from .. import Mesh

def test_tri_quad_pts_wts():
	
	# load mesh
	vertices, faces, groups, gnames = Mesh.load_by_extension( "meshes/Cylinder.vtk" )
	normals, v1s,v2s, areas = Mesh.local_basis_areas( vertices, faces )
	
	# get pts, wts
	pts,wts = MOM.get_quadrature_pts_wts( vertices, faces, order=2 )
	
	assert np.allclose( areas, np.sum(wts,axis=0) )
	
	# get displacement from pt0
	pt0s = vertices[faces[:,0]]
	pt1s = vertices[faces[:,1]]
	pt2s = vertices[faces[:,2]]
	V01s = pt1s - pt0s
	V02s = pt2s - pt0s
	V12s = pt2s - pt1s
	for pt_i in range(pts.shape[0]):
		ds = pts[pt_i,:,:] - pt0s
		
		# ensure displacement has no normal component
		assert np.allclose( np.vecdot( normals, ds ), 0.0 )
	
		# ensure angle between d and v1 less than between v2 and v1
		cross1 = np.cross( V01s, ds )
		cross2 = np.cross( ds, V02s )
		assert np.all( np.vecdot( cross1, normals ) > 0.0 )
		assert np.all( np.vecdot( cross2, normals ) > 0.0 )
		
		# repeat with displacment from pt1
		ds = pts[pt_i,:,:] - pt1s
		cross1 = np.cross( V12s, ds )
		assert np.all( np.vecdot( cross1, normals ) > 0.0 )
	


def test_RWG():
	
	# load mesh
	vertices, faces, groups, gnames = Mesh.load_by_extension( "meshes/Cylinder.vtk" )
	rwg_faces = MOM.assign_rwgs( vertices, faces )
	n_unk = len(rwg_faces)//2
	origins, areas, edge_lengths = MOM.get_rwg_parameters( vertices, rwg_faces )
	plus_minus = np.ones( (2,n_unk) )
	plus_minus[1,:] = -1
	plus_minus = plus_minus.reshape(-1)
	
	centroids = Mesh.get_centroids( vertices, rwg_faces )
	vals, divs = MOM.RWG( centroids, origins, areas, edge_lengths, plus_minus, compute_divergence=True )
	
	assert True
	
	
#	normals, v1s,v2s, areas = Mesh.local_basis_areas( vertices, faces )
#	
#	# Setup RWG basis function assignment
#	edge_map = Mesh.get_edges( faces )
#	unk_faces = np.vstack([ edge_map[k] for k in edge_map ])
#	n_unk = len(unk_faces)
#	
#	org_vert_inds = np.vstack([ np.setxor1d( faces[i], faces[j] ) for i,j in unk_faces ])
#	origin_ordinals = np.zeros( (n_unk,2), dtype=faces.dtype )
#	for i in range(2):
#		origin_ordinals[:,i] = np.argmin( np.abs(faces[ unk_faces[:,i] ] - org_vert_inds[:,i]), axis=1 )
#	
#	tri_inds = unk_faces.reshape(-1)
#	org_ords = origin_ordinals.reshape(-1)
#	plus_minus = plus_minus.reshape(-1)
#	vals, divs = MOM.RWG( centroids, vertices, faces, tri_inds, org_ords, plus_minus, compute_divergence=True )
#	
#	tol=1e-4
#	
#	pts_plus1 = centroids
	






















	
