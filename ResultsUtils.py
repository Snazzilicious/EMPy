"""Functions for reading and writing outputs from simulations.

Conventions:
	Azimuthal angle is referred to as 'X angle'
	Zenith angle is referred to as 'Z angle'
	Scattered fields transmit and receive angles are given in the order transmit x, transmit z, receive x, receive z
	Angles are in radians
"""
import numpy as np


from sklearn.neighbors import KNeighborsRegressor
from .Geometry import x_angle_z_angle_to_dir

class FieldRegressor :
	"""Function like object used to evaluate output fields at various incident and scattered angles.
	"""
	def xzxz2xyzxyz( xzxz_angs ):
		"""Get cartesian coordinates on the unit sphere from x & z angles.
		The regressor is based on Euclidean distance and so spherical coordinates are problematic.
		"""
		xyzxyz = np.zeros((len(xzxz_angs),6))
		xyzxyz[:,:3] = x_angle_z_angle_to_dir( xzxz_angs[:,0], xzxz_angs[:,1] )
		xyzxyz[:,3:] = x_angle_z_angle_to_dir( xzxz_angs[:,2], xzxz_angs[:,3] )
		
		return xyzxyz
	
	def __init__( self, xzxz_angs, fld ):
		"""Construct and fit the object to field data.
		
		Arguments
			xzxz_angs : ndarray of shape ( num_samples, 4 )
				Incident and scattered angles for each field sample.
			fld : numpy array of complex of shape ( num_samples[, ndim] )
				Scattered field to which to fit regressor.
		"""
		xyzxyz = FieldRegressor.xzxz2xyzxyz( xzxz_angs )
		
		self.feature_shape = fld.shape[1:]
		self.complex_field = np.any(np.iscomplex(fld))
		
		if self.complex_field:
			fld = np.column_stack(( np.real(fld), np.imag(fld) ))
		
		self.knr = KNeighborsRegressor( n_neighbors=1, weights='distance' )
		self.knr.fit( xyzxyz, fld )
	
	def __call__( self, xzxz_angs ):
		"""Evaluate scattered field at specified points.
		
		Arguments
			xzxz_angs : ndarray of shape ( num_eval_pts, 4 )
				Incident and scattered angles at which to calculate the field.
			
		Returns
			fld : numpy array of complex of shape ( num_eval_pts[, ndim] )
				Scattered field computed at each evaluation point.
		"""
		xyzxyz = FieldRegressor.xzxz2xyzxyz( xzxz_angs )
		
		pred = self.knr.predict( xyzxyz )
		
		if self.complex_field:
			ncol = pred.shape[1]
			pred = pred[:,:int(ncol/2)] + 1j*pred[:,int(ncol/2):]
		
		return pred.reshape( (-1,) + self.feature_shape )
		


