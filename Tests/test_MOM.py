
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
	
