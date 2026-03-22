
import numpy as np

from .. import EM


def test_G_gradients():
	
	k = 1.0
	N = 10

	x = 2*np.random.random((10,3))-1
	y = 2*np.random.random((10,3))-1
	
	G, dG, ddG = EM.Helmholtz_G( x, y, k, compute_dG=True, compute_ddG=True )
	
	for di in range(3):
		dx = 1e-5
		
		xplus = x.copy()
		xplus[:,di] += dx
		xminus = x.copy()
		xminus[:,di] -= dx
		
		Gplus, dGplus = EM.Helmholtz_G( xplus, y, k, compute_dG=True, compute_ddG=False )
		Gminus, dGminus = EM.Helmholtz_G( xminus, y, k, compute_dG=True, compute_ddG=False )
		
		deltaG = (Gplus - Gminus) / (2*dx)
		delta_delta_G = (dGplus - dGminus) / (2*dx)
		
		assert np.max(np.abs( deltaG - dG[:,di] )) < dx
		
		assert np.max(np.abs( delta_delta_G - ddG[:,:,di] )) < dx


def test_G_ff():
	
	k = 1.2
	N = 10
	
	R = 1e9
	x = R*( 2*np.random.random(3)-1 )
	R = np.linalg.norm(x)
	obs_dir = x / R
	
	y = 2*np.random.random((10,3))-1
	
	G = EM.Helmholtz_G( x, y, k )
	G_ff = EM.G_ff( obs_dir, y, k )
	
	phase = np.exp( -1j * k * R )
	
	assert np.allclose( R*G, phase*G_ff )
