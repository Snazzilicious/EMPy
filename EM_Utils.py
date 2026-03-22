"""Formulas from the field of Electromagnetic modeling.
"""


import numpy as np

from scipy.constants import c, epsilon_0, mu_0
eps = epsilon_0
mu = mu_0

def omega_from_Hz( freq ):
	"""Compute the angular frequency in the time-dependent part of time-harmonic solutions e^{i \\omega t}.
	
	Arguments
		freq : array_like
			The frequencies in Hertz.
	
	Returns
		omega : numpy array of floats, same shape as freq.
			The angular frequencies in radians per second.
	"""
	return 2*np.pi*freq

def k_from_omega( w ):
	"""Compute the wave number.
	
	Arguments
		w : array_like
			The angular frequencies in radians per second.
	
	Returns
		k : numpy array of floats, same shape as w
			The wave numbers in radians per meter.
	"""
	return w/c

def omega_from_k( k ):
	"""Compute the angular frequency in the time-dependent part of time-harmonic solutions e^{i \\omega t}.
	
	Arguments
		k : array_like
			The wave numbers in radians per meter.
	
	Returns
		omega : numpy array of floats, same shape as k
			The angular frequencies in radians per second.
	"""
	return c*k


"""Plane wave E-H conversions
"""

def H_from_E( p,E ):
	"""Computes the H vector associated with a plane wave with given direction and E vector.
	
	Arguments
		p : array_like, last dimension must be '3'
			The propagation direction(s) of the plane wave.
		E : array_like, last dimension must be '3'
			The electric field polarization vector(s) of the plane wave.
	
	Returns
		H : array_like, last dimension is '3'
			The magnetic polarization vector(s) of the plane wave.
	"""
	return np.sqrt( eps/mu ) * np.cross( p, E )

def E_from_H( p,H ):
	"""Computes the E vector associated with a plane wave with given direction and H vector.
	
	Arguments
		p : array_like, last dimension must be '3'
			The propagation direction(s) of the plane wave.
		H : array_like, last dimension must be '3'
			The magnetic polarization vector(s) of the plane wave.
	
	Returns
		E : array_like, last dimension is '3'
			The electric field polarization vector(s) of the plane wave.
	"""
	return np.sqrt( mu/eps ) * np.cross( H, p )


def planewave( k, prop, pol, pts ):
	"""Functional form of a plane wave.
	
	Arguments
	
	Returns
	"""
	return np.outer( np.exp( -1j * k * pts.dot(prop) ), pol )




"""Green's function
"""


def Helmholtz_G( x, y, k, compute_dG=False, compute_ddG=False ):
	"""Helmholtz Green's function and optionally its first and second gradients w.r.t. x.
	
	Arguments
		x : array-like of floats, shape ( N, 3 )
			The field or observation point.
		y : array-like of floats, shape ( N, 3 )
			The source point.
		k : float
			The wave number in radians per meter.
		compute_dG : bool, optional [False]
			Whether or not to return the gradient of G w.r.t. x.
		compute_ddG : bool, optional [False]
			Whether or not to return the hessian of G w.r.t. x.
	
	Returns
		G : array-like of floats
			The value of the Helmholtz Green's function evaluted at all pairs of points passed in.
		dG : array-like of floats, shape ( N, 3 )
			The gradient of the Helmholtz Green's function evaluted at all pairs of points passed in.
			Only returned if compute_dG or compute_ddG.
		ddG : array-like of floats, shape ( N, 3, 3 )
			The hessian of the Helmholtz Green's function evaluted at all pairs of points passed in.
			Only returned if compute_ddG.
	"""
	r = x - y
	R = np.linalg.norm( r, axis=-1 )
	G = -np.exp( -1j*k*R ) / ( 4*np.pi * R )
	
	if not (compute_dG or compute_ddG) :
		return G
	
	R_inv = R**(-1)
	dR = R_inv * r.T
	P = -1j*k - R_inv
	dG = G * P * dR
	
	if not compute_ddG :
		return G, dG.T
	
	dRdR = np.matmul( dR.T.reshape((-1,3,1)), dR.T.reshape((-1,1,3)) ).T
	ddR = ( -dRdR.T + np.eye(3) ).T / R
	ddG = G * ( ( P**2 + R_inv**2 ) * dRdR + P * ddR )
	
	return G, dG.T, ddG.T


def G( x, y, k ):
	"""Helmholtz Green's function.
	
	Arguments
		x : array-like of floats, shape ( N, 3 )
			The field or observation point.
		y : array-like of floats, shape ( N, 3 )
			The source point.
		k : float
			The wave number in radians per meter.
	
	Returns
		G : array-like of floats
			The value of the Helmholtz Green's function evaluted at all pairs of points passed in.
	"""
	R = np.linalg.norm( x-y, axis=-1 )
	return -np.exp( -1j*k*R ) / ( 4*np.pi * np.maximum( R, 1e-15 ) )

def gradx_G( x, y, k ):
	"""Gradient of the Helmholtz Green's function with respect to x.
	
	Arguments
		x : array-like of floats, shape ( N, 3 )
			The field or observation point.
		y : array-like of floats, shape ( N, 3 )
			The source point.
		k : float
			The wave number in radians per meter.
	
	Returns
		gradG : array-like of floats
			The gradient of the Helmholtz Green's function w.r.t. x, evaluted at all pairs of points passed in.
	"""
	r = x - y
	R = np.linalg.norm( r, axis=1 )
	return ( r.T * ( 1j*k*R + 1 ) * np.exp( -1j*k*R ) / ( 4*np.pi * np.maximum( R**3, 1e-15 ) ) ).T


	
	

def G_ff( p, y, k ):
	"""Approximate Helmholtz Green's function for large observation distance.
	
	Arguments
		p : array-like of floats, shape ( N, 3 )
			Unit vector in the observation direction.
		y : array-like of floats, shape ( N, 3 )
			The source point.
		k : float
			The wave number in radians per meter.
	
	Returns
		G_ff : array-like of floats
			The value of the farfield Helmholtz Green's function evaluted at all pairs of points passed in.
	"""
	return -np.exp( 1j * k * np.vecdot( p, y ) ) / (4*np.pi)


def G_extracted( x, y, k ):
	"""Helmholtz Green's function with the singularity removed for numerical integration.
	A complete calculation of the integral must be supplemented by analytical integration of -1 / ( 4 \\pi R )
	over the same domain.
	The calculation is accomplished via Taylor series, so is only valid out to about k*R = 0.1.
	
	Arguments
		x : array-like of floats, shape ( N, 3 )
			The field or observation point.
		y : array-like of floats, shape ( N, 3 )
			The source point.
		k : float
			The wave number in radians per meter.
	
	Returns
		G : array-like of floats
			The value of the Helmholtz Green's function evaluted at all pairs of points passed in.
	"""
	R = np.linalg.norm( x-y, axis=-1 )
	return ( 1j*k / ( 4*np.pi ) ) + ( k**2 * R / ( 8*np.pi ) ) - ( 1j * k**3 * R**2 / ( 24*np.pi ) )


def G_extracted_correction( tri_area ):
	"""Approximate integral of -1 / ( 4 \\pi R ) over a mesh triangle
	"""
	return - tri_area / ( 4*np.pi )
	


"""Working with E field
"""
from .Geometry import r_hat

def E_farfield( obs_dir, k, currents, pts, wts ):
	"""Computes the electric far field scattered by electric currents.
	
	Arguments
		obs_dir : array-like of floats, shape ( N, 3 )
			Unit vector in the observation direction.
		k : float
			The wave number in radians per meter.
		currents : array-like of complex, shape ( N, 3 )
			The electric currents radiating the E field.
		pts : array-like of floats, shape ( N, 3 )
			The points in 3D space at which the currents were evaluated.
		wts : array-like of floats of length N
			The numerical integration weights for each of the points.
	
	Returns
		E_ff : array-like of complex of length 3
			The electric far field scattered in the direction obs_dir.
	"""
	w = omega_from_k(k)
	
	ff = ( 1j * w * mu ) * np.sum( wts * G_ff( obs_dir, pts, k ) * currents.T, axis=1 )
	ff -= ff.dot(obs_dir) * obs_dir
	
	return ff

def bistatic_E_field( x_z_angles, k, currents, pts, wts ):
	"""Computes the electric far field scattered by electric currents
	in a variety of directions.
	
	Arguments
		x_z_angles : array-like of floats, shape ( M, 2 )
			The angles, in radians defining the scattering directions for each far field evaluation.
			x_z_angles[i,0] is the angle from the x-axis in the XY plane and x_z_angles[i,1] is from the z-axis,
			for the ith observation direction.
		k : float
			The wave number in radians per meter.
		currents : array-like of complex, shape ( N, 3 )
			The electric currents radiating the E field.
		pts : array-like of floats, shape ( N, 3 )
			The points in 3D space at which the currents were evaluated.
		wts : array-like of floats of length N
			The numerical integration weights for each of the points.
	
	Returns
		E_ff : array-like of complex, shape ( M, 3 )
			The electric far field scattered in each direction defined by the x_z_angles.
	"""
	ffs=np.zeros([len(x_z_angles),3],dtype=np.complex128)
	
	for i,(x_angle,z_angle) in enumerate(x_z_angles):
		obs_dir = r_hat( x_angle, z_angle )
		ffs[i] = E_farfield( obs_dir, k, currents, pts, wts )
	
	return ffs

def E_farfield_at_pos( origin, pos, k, currents, pts, wts ):
	ffs=np.zeros([len(pos),3],dtype=np.complex128)
	
	for i,(o,p) in enumerate(zip(origin,pos)):
		R = p-o
		norm_R = np.linalg.norm(R)
		obs_dir = R/norm_R
		ffs[i] = np.exp( -1j * k * norm_R ) * E_farfield( obs_dir, k, currents, pts-o, wts ) / norm_R
	
	return ffs



"""Working with H field
"""
def H_farfield( obs_dir, k, currents, pts, wts ):
	"""Computes the magnetic far field scattered by electric currents.
	
	Arguments
		obs_dir : array-like of floats, shape ( N, 3 )
			Unit vector in the observation direction.
		k : float
			The wave number in radians per meter.
		currents : array-like of complex, shape ( N, 3 )
			The electric currents radiating the H field.
		pts : array-like of floats, shape ( N, 3 )
			The points in 3D space at which the currents were evaluated.
		wts : array-like of floats of length N
			The numerical integration weights for each of the points.
	
	Returns
		H_ff : array-like of complex of length 3
			The magnetic far field scattered in the direction obs_dir.
	"""
	V = np.cross( currents, obs_dir )
	ff = ( -1j * k ) * np.sum( wts * G_ff( obs_dir, pts, k ) * V.T, axis=1 )
	
	return ff
	

def bistatic_H_field( x_z_angles, k, currents, pts, wts ):
	"""Computes the magnetic far field scattered by electric currents
	in a variety of directions.
	
	Arguments
		x_z_angles : array-like of floats, shape ( M, 2 )
			The angles, in radians defining the scattering directions for each far field evaluation.
			x_z_angles[i,0] is the angle from the x-axis in the XY plane and x_z_angles[i,1] is from the z-axis,
			for the ith observation direction.
		k : float
			The wave number in radians per meter.
		currents : array-like of complex, shape ( N, 3 )
			The electric currents radiating the H field.
		pts : array-like of floats, shape ( N, 3 )
			The points in 3D space at which the currents were evaluated.
		wts : array-like of floats of length N
			The numerical integration weights for each of the points.
	
	Returns
		H_ff : array-like of complex, shape ( M, 3 )
			The magnetic far field scattered in each direction defined by the x_z_angles.
	"""
	ffs=np.zeros([len(x_z_angles),3],dtype=np.complex128)
	
	for i,(x_angle,z_angle) in enumerate(x_z_angles):
		obs_dir = r_hat( x_angle, z_angle )
		ffs[i] = H_farfield( obs_dir, k, currents, pts, wts )
	
	return ffs

def bistatic_H_field_contribution( x_z_angles, k, currents, pts, wts ):
	
	contribs=[]
	
	for i,(x_angle,z_angle) in enumerate(x_z_angles):
		obs_dir = r_hat( x_angle, z_angle )
		V = np.cross( currents, obs_dir )
		contribs.append( ( -1j * k ) * wts * G_ff( obs_dir, pts, k ) * V.T )
	
	return contribs


""" For presenting farfield
"""
from .Geometry import z_angle_hat, x_angle_hat

def projected_farfield( x_z_angles, ffs ):
	"""Project farfield onto spherical surface basis vectors.
	
	Arguments
		x_z_angles : ndarray of float of shape ( num_field_samples, 2 )
			The scattering angles of the farfield samples.
		ffs : ndarray of complex of shape ( num_field_samples, 3 )
			The farfield vector in cartesian 3 space to be projected onto
			the spherical surface basis vectors.
	
	Returns
		coefs_x_angle : numpy array of complex of length num_field_samples
			The farfield component in the x-angle direction.
		coefs_z_angle : numpy array of complex of length num_field_samples
			The farfield component in the z-angle direction.
	"""
	ref_vecs_z = z_angle_hat( x_z_angles[:,0], x_z_angles[:,1] )
	ref_vecs_x = x_angle_hat( x_z_angles[:,0], x_z_angles[:,1] )
	coefs_z_angle = np.vecdot( ffs, ref_vecs_z )
	coefs_x_angle = np.vecdot( ffs, ref_vecs_x )

	return coefs_x_angle, coefs_z_angle


def to_dBsm( x ):
	"""Convert to decibels per square meter.
	For RCSs, pass in |E_s|/|E_i|.
	
	Arguments
		x : ndarray of complex
			Value(s) to be converted.
	
	Returns
		dBsm : ndarray of floats
			10*log_10( 4\\pi (x)^2 + 1e-12 )
	"""
	# For RCS: 10*log_10( 4\pi ( |E_s|/|E_i| )^2 )
	return 10*np.log10( 4*np.pi*np.abs( x )**2+1e-12 )





