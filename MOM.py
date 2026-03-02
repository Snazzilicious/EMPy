
import numpy as np
from scipy.linalg import lstsq

from . import Mesh

def get_quadrature_pts_wts( vertices, faces, order=3, areas=None ):
	
	# get quadrature points and weights on triangle defined by (0,0), (1,1), (1,-1)
	gl_pts, gl_wts = np.polynomial.legendre.leggauss(order)

	x,y = np.meshgrid( gl_pts, gl_pts )
	x = (x+1)/2
	y *= x
	ref_pts = np.column_stack(( x.reshape(-1), y.reshape(-1) ))

	wts_x, wts_y = np.meshgrid( gl_wts, gl_wts )
	wts_x /= 2
	wts_y *= x
	ref_wts = ( wts_x * wts_y ).reshape(-1)
	
	# Map reference triangle to mesh triangles
	# compute mapping via least squares u = xA+c
	A = np.array([ [0.0,0.0,1.0], [1.0,1.0,1.0], [1.0,-1.0,1.0] ])
	n_faces = len(faces)
	tri_verts = np.zeros((n_faces,3,3)) # face, vert, xyz
	for i in range(3):
		tri_verts[:,i,:] = vertices[faces[:,i]]
	
	coefs,_,_,_ = lstsq( A, tri_verts )
	As = coefs[:,:2,:]
	cs = coefs[:,2,:]
	
	# use mapping to compute eval points for each mesh triangle
	n_pts = len(ref_wts)
	pts = np.zeros(( n_pts, n_faces, 3 ))
	for i in range(n_pts):
		np.vecmat( ref_pts[i,:], As, out=pts[i] )
		pts[i,:,:] += cs
	
	if areas is None:
		_,_,_,areas = Mesh.local_basis_areas( vertices, faces )
	wts = np.outer( ref_wts, areas )
	
	return pts,wts



def RWG( x, vertices, faces, areas, tri_inds, origin_ords, plus_minus ):

	sorted_inds = np.zeros( faces.shape, dtype=faces.dtype )
	for i in range(3):
		sorted_inds[:,i] = faces[ tri_inds, (origin_ords+i)%3 ]
	
	r = x - vertices[ sorted_inds[:,0] ]
	l = np.linalg.norm( vertices[ sorted_inds[:,1] ] - vertices[ sorted_inds[:,2] ], axis=1 )
	
	rwg =  plus_minus * l * r / ( 2 * areas )
	
	return rwg
	
	


	
