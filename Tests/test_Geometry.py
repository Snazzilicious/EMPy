
from .. import Geometry as geo

import numpy as np


def test_to_cartesian():

	# Easy ones
	x, y, z = geo.spherical_to_cartesian(1.0, 0.0, np.pi/2)
	assert np.isclose(x, 1.0)
	assert np.isclose(y, 0.0)
	assert np.isclose(z, 0.0)

	x, y, z = geo.spherical_to_cartesian(1.0, np.pi/2, np.pi/2)
	assert np.isclose(x, 0.0)
	assert np.isclose(y, 1.0)
	assert np.isclose(z, 0.0)

	x, y, z = geo.spherical_to_cartesian(1.0, np.pi/4, np.pi/2)
	assert np.isclose(x, 1.0/np.sqrt(2))
	assert np.isclose(y, 1.0/np.sqrt(2))
	assert np.isclose(z, 0.0)
	
	# r is zero
	x, y, z = geo.spherical_to_cartesian(0.0, np.pi/6, np.pi/3)
	assert np.isclose(x, 0.0)
	assert np.isclose(y, 0.0)
	assert np.isclose(z, 0.0)
	
	# z_angle is zero or \pi
	x, y, z = geo.spherical_to_cartesian(1.1, np.pi/6, 0.0)
	assert np.isclose(x, 0.0)
	assert np.isclose(y, 0.0)
	assert np.isclose(z, 1.1)

	x, y, z = geo.spherical_to_cartesian(1.1, np.pi/6, np.pi)
	assert np.isclose(x, 0.0)
	assert np.isclose(y, 0.0)
	assert np.isclose(z, -1.1)
	
	# Array inputs / broadcasting
	r_arr = np.array([1.0, 1.0, 1.0])
	x_angle_arr = np.array([0.0, np.pi/2, 0.0])
	z_angle_arr = np.array([np.pi/2, np.pi/2, 0.0])
	x, y, z = geo.spherical_to_cartesian(r_arr, x_angle_arr, z_angle_arr)
	assert np.allclose(x, [1.0, 0.0, 0.0])
	assert np.allclose(y, [0.0, 1.0, 0.0])
	assert np.allclose(z, [0.0, 0.0, 1.0])


def test_to_spherical():

	# Easy ones
	r, x_angle, z_angle = geo.cartesian_to_spherical(1.0, 0.0, 0.0)
	assert np.isclose(r, 1.0)
	assert np.isclose(x_angle, 0.0)
	assert np.isclose(z_angle, np.pi/2)

	r, x_angle, z_angle = geo.cartesian_to_spherical(1.0, 1.0, 0.0)
	assert np.isclose(r, np.sqrt(2))
	assert np.isclose(x_angle, np.pi/4)
	assert np.isclose(z_angle, np.pi/2)
	
	# x and y are zero
	r, x_angle, z_angle = geo.cartesian_to_spherical(0.0, 0.0, 2.0)
	assert np.isclose(r, 2.0)
	assert np.isclose(x_angle, 0.0)
	assert np.isclose(z_angle, 0.0)

	r, x_angle, z_angle = geo.cartesian_to_spherical(0.0, 0.0, -2.0)
	assert np.isclose(r, 2.0)
	assert np.isclose(x_angle, 0.0)
	assert np.isclose(z_angle, np.pi)
	
	# y and z are zero
	r, x_angle, z_angle = geo.cartesian_to_spherical(3.0, 0.0, 0.0)
	assert np.isclose(r, 3.0)
	assert np.isclose(x_angle, 0.0)
	assert np.isclose(z_angle, np.pi/2)

	r, x_angle, z_angle = geo.cartesian_to_spherical(-3.0, 0.0, 0.0)
	assert np.isclose(r, 3.0)
	assert np.isclose(x_angle, np.pi)
	assert np.isclose(z_angle, np.pi/2)
	
	# x, y, and z are zero
	r, x_angle, z_angle = geo.cartesian_to_spherical(0.0, 0.0, 0.0)
	assert np.isclose(r, 0.0)
	assert np.isclose(x_angle, 0.0)
	assert np.isclose(z_angle, np.pi/2)
	
	# Array inputs
	x_arr = np.array([1.0, 0.0, 0.0])
	y_arr = np.array([0.0, 1.0, 0.0])
	z_arr = np.array([0.0, 0.0, 1.0])
	r, x_angle, z_angle = geo.cartesian_to_spherical(x_arr, y_arr, z_arr)
	assert np.allclose(r, [1.0, 1.0, 1.0])
	assert np.allclose(x_angle, [0.0, np.pi/2, 0.0])
	assert np.allclose(z_angle, [np.pi/2, np.pi/2, 0.0])


def is_unit_vector( v ):
	return np.isclose( np.linalg.norm(v), 1.0 )

def test_unit_vectors():
	
	# Easy ones
	r = geo.r_hat(0.0, np.pi/2)
	x_ang = geo.x_angle_hat(0.0)
	z_ang = geo.z_angle_hat(0.0, np.pi/2)
	
	assert np.allclose(r, [1.0, 0.0, 0.0])
	assert np.allclose(x_ang, [0.0, 1.0, 0.0])
	assert np.allclose(z_ang, [0.0, 0.0, -1.0])
	
	assert is_unit_vector(r)
	assert is_unit_vector(x_ang)
	assert is_unit_vector(z_ang)
	
	# Orthogonality checks
	assert np.isclose(np.dot(r, x_ang), 0.0)
	assert np.isclose(np.dot(r, z_ang), 0.0)
	assert np.isclose(np.dot(x_ang, z_ang), 0.0)
	
	# Another point
	r2 = geo.r_hat(np.pi/4, np.pi/3)
	x_ang2 = geo.x_angle_hat(np.pi/4)
	z_ang2 = geo.z_angle_hat(np.pi/4, np.pi/3)
	
	assert is_unit_vector(r2)
	assert is_unit_vector(x_ang2)
	assert is_unit_vector(z_ang2)
	assert np.isclose(np.dot(r2, x_ang2), 0.0)
	assert np.isclose(np.dot(r2, z_ang2), 0.0)
	assert np.isclose(np.dot(x_ang2, z_ang2), 0.0)

	# z_angle is zero or \pi
	# North pole
	r_n = geo.r_hat(0.0, 0.0)
	x_ang_n = geo.x_angle_hat(0.0)
	z_ang_n = geo.z_angle_hat(0.0, 0.0)
	assert np.allclose(r_n, [0.0, 0.0, 1.0])
	assert np.allclose(z_ang_n, [1.0, 0.0, 0.0])
	assert is_unit_vector(r_n)
	assert is_unit_vector(x_ang_n)
	assert is_unit_vector(z_ang_n)
	
	# South pole
	r_s = geo.r_hat(0.0, np.pi)
	x_ang_s = geo.x_angle_hat(0.0)
	z_ang_s = geo.z_angle_hat(0.0, np.pi)
	assert np.allclose(r_s, [0.0, 0.0, -1.0])
	assert np.allclose(z_ang_s, [-1.0, 0.0, 0.0])
	assert is_unit_vector(r_s)
	assert is_unit_vector(x_ang_s)
	assert is_unit_vector(z_ang_s)
	
	# variety of dimensions of inputs
	x_angles = np.array([0.0, np.pi/2])
	z_angles = np.array([np.pi/2, np.pi/2])
	
	r_vecs = geo.r_hat(x_angles, z_angles)
	x_vecs = geo.x_angle_hat(x_angles)
	z_vecs = geo.z_angle_hat(x_angles, z_angles)
	
	assert r_vecs.shape == (2, 3)
	assert x_vecs.shape == (2, 3)
	assert z_vecs.shape == (2, 3)
	
	assert np.allclose(r_vecs[0], [1.0, 0.0, 0.0])
	assert np.allclose(r_vecs[1], [0.0, 1.0, 0.0])
	assert np.allclose(x_vecs[0], [0.0, 1.0, 0.0])
	assert np.allclose(x_vecs[1], [-1.0, 0.0, 0.0])
	assert np.allclose(z_vecs[0], [0.0, 0.0, -1.0])
	assert np.allclose(z_vecs[1], [0.0, 0.0, -1.0])
	
	assert np.allclose(np.linalg.norm(r_vecs, axis=-1), 1.0)
	assert np.allclose(np.linalg.norm(x_vecs, axis=-1), 1.0)
	assert np.allclose(np.linalg.norm(z_vecs, axis=-1), 1.0)
