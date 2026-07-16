"""Module for acquiring inputs from the user.
"""

from .hmath.clustering import DenseAdmissibility
from argparse import ArgumentParser

def parse_si_prefix(s):
	"""Parses a float from a string that may contain a magnitude prefix, e.g. '5.5G' parses to 5.5e9.
	"""
	prefixes = {"G":1e9, "M":1e6, "K":1e3, "k":1e3, "m":1e-3, "u":1e-6, "n":1e-9}
	if s[-1] in prefixes:
		return float(s[:-1]) * prefixes[s[-1]]
	else:
		return float(s)


def get_standard_arg_parser():
	"""Returns an argparse.ArgumentParser with arguments common to all applications.
	"""
	p = ArgumentParser()

	p.add_argument('input', help='name of input file')

	p.add_argument('--version', action='store_true', help='print version and exit')

	p.add_argument('--mesh', help='name of mesh file')

	p.add_argument('--frequency', type=parse_si_prefix, help='excitation frequency in Hz')

	p.add_argument('--output', help='name for output files')

	return p



import json

def read_input_file( fname ):
	"""Parses input file.

	Returns
		content : dict
			Content of the input file organized by the json module.
			Keywords are keys and input values are the mapped values.
	"""
	f = open( fname, "r" )
	content = json.load( f )
	f.close()

	# TODO validate content

	return content

import numpy as np

from . import EM
from . import Geometry

class PlanewaveDescriptor :
	"""Descriptor for a plane‑wave excitation.

	This class encapsulates the definition of a single plane‑wave excitation.
	It stores the geometric orientation (angles) and the polarization components, and
	provides properties for the propagation direction and polarization vectors,
	as well as a callable interface to evaluate the field on a set of points,
	and a helper to generate a grid of rays for far‑field calculations.

	Attributes
	----------
	type_string : str
		Identifier used when serialising (always ``"planewave"``).

	Parameters
	----------
	x_angle : float
		Angle from the x‑axis (radians).
	z_angle : float
		Angle from the z‑axis (radians).
	x_component : float
		Amplitude of the field component along the local x‑angle-direction.
	z_component : float
		Amplitude of the field component along the local z‑angle-direction.

	Example usage
	-------------
	# Create a descriptor for a wave pointing +x with a 45 degree tilt in z,
	# polarized along the local y‑axis.
	pw = PlanewaveDescriptor(x_angle=0.0, z_angle=np.pi/4,
							 x_component=1.0, z_component=0.0)

	# Propagation direction and polarization vectors
	d = pw.direction
	p = pw.polarization

	# Evaluate the field on a point cloud `pts` with wavenumber `k`
	E = pw(pts, k)

	# For ray‑based far‑field calculations:
	ray_dirs, ray_orgs, ray_pols = pw.get_rays(
		mesh_center=np.array([0,0,0]),
		mesh_diam=0.01,
		ray_spacing=0.001,
		k=k
	)
	"""
	type_string = "planewave"

	def __init__( self, x_angle, z_angle, x_component, z_component ):
		"""Initialize a plane‑wave descriptor.

		Parameters
		----------
		x_angle : float
			Angle from the x‑axis (radians).
		z_angle : float
			Angle from the z‑axis (radians).
		x_component : float
			Amplitude along the local x‑angle-direction.
		z_component : float
			Amplitude along the local z‑angle-direction.
		"""
		self.x_angle = x_angle
		self.z_angle = z_angle
		self.x_component = x_component
		self.z_component = z_component

	@property
	def direction(self):
		"""Propagation direction unit vector.

		Returns
		-------
		np.ndarray
			3‑element unit vector derived from ``x_angle`` and ``z_angle``.
		"""
		return Geometry.x_angle_z_angle_to_dir( self.x_angle, self.z_angle )

	@property
	def polarization(self):
		"""Polarization vector of the plane wave.

		Returns
		-------
		np.ndarray
			Vector equal to ``x_component * x_angle_hat + z_component * z_angle_hat``.
		"""
		x_angle_hat = Geometry.x_angle_hat( self.x_angle, self.z_angle )
		z_angle_hat = Geometry.z_angle_hat( self.x_angle, self.z_angle )
		return self.x_component*x_angle_hat + self.z_component*z_angle_hat

	def __call__( self, pts, k ):
		"""Evaluate the plane‑wave field at given points.

		Parameters
		----------
		pts : np.ndarray
			Array of observation points (shape ``(..., 3)``).
		k : float
			Wavenumber (2 pi / wavelength).

		Returns
		-------
		np.ndarray
			Field values at ``pts``.
		"""
		return EM.planewave( k, self.direction, self.polarization, pts )

	def __str__(self):
		"""String representation of the descriptor.

		Returns
		-------
		str
			``"planewave:x_angle:z_angle:x_component:z_component"``
		"""
		return f"{self.type_string}:{self.x_angle}:{self.z_angle}:{self.x_component}:{self.z_component}"

	def get_rays( self, mesh_center, mesh_diam, ray_spacing, k ):
		"""Generate a uniform grid of rays sampling the plane wave.

		Parameters
		----------
		mesh_center : np.ndarray
			Center of the mesh (3‑vector).
		mesh_diam : float
			Diameter of the mesh region.
		ray_spacing : float
			Desired spacing between adjacent rays (must be < ``mesh_diam``).
		k : float
			Wavenumber.

		Returns
		-------
		ray_dirs : np.ndarray of floats of shape ( n_rays, 3 )
			Array of direction vectors (identical for all rays).
		ray_orgs : np.ndarray of floats of shape ( n_rays, 3 )
			Origins of each ray on the mesh front.
		ray_pols : np.ndarray of complex of shape ( n_rays, 3 )
			Polarization vectors evaluated at each origin.
		"""
		if ray_spacing > mesh_diam :
			raise ValueError(f"Ray spacing, {ray_spacing}, must be smaller than mesh diameter, {mesh_diam}.")

		rays_u = int( mesh_diam / ray_spacing ) +1
		rays_v = int( mesh_diam / ray_spacing ) +1
		n_init_rays = rays_u * rays_v

		d = self.direction
		ray_dirs = np.tile( d, (n_init_rays,1) )

		wave_front_center = mesh_center - mesh_diam * d
		wave_front_u = np.array([ np.sin(self.x_angle), -np.cos(self.x_angle), 0.0 ]) # TODO use x_hat, z_hat
		wave_front_v = np.array([ -np.cos(self.x_angle)*np.cos(self.z_angle), -np.sin(self.x_angle)*np.cos(self.z_angle), np.sin(self.z_angle) ])

		ray_orgs = np.tile( wave_front_center, (n_init_rays,1) )
		inds = np.arange( n_init_rays )
		i_inds = inds // rays_u
		j_inds = inds % rays_u
		u = ( i_inds * ray_spacing ) - ( rays_u * ray_spacing )/2.0
		v = ( j_inds * ray_spacing ) - ( rays_u * ray_spacing )/2.0
		ray_orgs += np.outer( u, wave_front_u ) + np.outer( v, wave_front_v )

		ray_pols = EM.planewave( k, self.direction, self.polarization, ray_orgs )

		return ray_dirs, ray_orgs, ray_pols



class MonostaticDescriptor :
	"""Descriptor for a monostatic far‑field sweep, i.e., the same antenna (or source) both transmits and receives.
	Each sweep consists of a collection of observation angles (x‑ and z‑angles) at which the far‑field is evaluated.

	Attributes
	----------
	type_string : str
		Identifier used when serialising (always ``"monostatic_sweep"``).
	n_monostatic : int
		Class‑level counter of how many monostatic descriptors have been created.
		Used for default labeling.
	"""
	type_string = "monostatic_sweep"
	n_monostatic=0

	def from_dict( d ):
		"""Factory method that creates a MonostaticDescriptor from a dictionary (JSON‑like) representation.

		Parameters
		----------
		d : dict
			Dictionary containing ``x_angles``, ``z_angles`` and optional ``angle_units``.

		Returns
		-------
		MonostaticDescriptor
			Instance populated with the supplied angles and a generated label if none is provided.
		"""
		MonostaticDescriptor.n_monostatic += 1
		label = d.get( "label", str(MonostaticDescriptor.n_monostatic) )

		xz_angles = []
		for x,z in zip(d["x_angles"],d["z_angles"]):
			xz_angles.append([x,z])
		xz_angles = np.vstack( xz_angles )

		units = d.get( "angle_units", "radians" )
		if not units in ["radians","degrees"]:
			raise ValueError(f"Invalid angle units {units}.")

		if units == "degrees":
			xz_angles = np.deg2rad( xz_angles, out=xz_angles )

		return MonostaticDescriptor( xz_angles, label )


	def __init__( self, xz_angles, label ):
		"""Initialise the descriptor.

		Parameters
		----------
		xz_angles : np.ndarray
			Array of shape (N, 2) containing x- and z-angles (in radians).
		label : str, optional
			Human‑readable label for the sweep.

		Notes
		-----
		The method also computes the list of excitations and builds an index mapping.
		"""
		self.label = label
		self.angles=xz_angles

		excs = self.get_excitations()
		
		# Map each unique excitation to a list of its indices
		self.exc_inds = {}
		for i, e in enumerate(excs):
			e_str = str(e)
			if e_str not in self.exc_inds:
				self.exc_inds[e_str] = []
			self.exc_inds[e_str].append(i)


	def to_dict( self ):
		"""Serialise back to a dictionary containing the type, label, and angle lists (converted to degrees).

		Returns
		-------
		d : dict
			Dictionary containing ``x_angles``, ``z_angles``, from which this instance can be reconstructed.
		"""
		d = {
			"type" : MonostaticDescriptor.type_string,
			"label" : self.label,
			"x_angles" : list( np.rad2deg( self.angles[:,0] ) ),
			"z_angles" : list( np.rad2deg( self.angles[:,1] ) ),
			"angle_units" : "degrees"
		}

		return d


	@property
	def n_angles(self):
		"""Number of observation angles
		"""
		return len(self.angles)

	def get_excitations( self ):
		"""Creates two plane‑wave excitations (one x-angle‑polarised, one z‑angle-polarised)
		for each [x, z] angle pair in self.angles.
		
		Returns
		-------
		excs : list of PlanewaveDescriptors
			All the excitations needed to compute the sweep.
		"""
		excs=[]

		for x,z in self.angles:
			x_ang = x + np.pi
			z_ang = np.pi - z

			excs.append( PlanewaveDescriptor( x_ang, z_ang, -1.0, 0.0 ) )
			excs.append( PlanewaveDescriptor( x_ang, z_ang, 0.0, 1.0 ) )

		return excs


	def compute_observation( self, k, J_dict, pts, wts, fld_type="E", out=None ):
		"""Evaluates the far‑field for all excitations.
		
		Parameters
		----------
		k : float
			Wavenumber (2 pi / wavelength).
		J_dict : dict
			Dictionary of currents induced by each excitation.
			The keys should be the string representation of each of this object's excitations
			and the value should be an ndarray of complex of shape (N,3).
		pts : np.ndarray of float shape (N,3)
			Quadrature points corresponding to the current values in J_dict.
		wts : np.ndarray of float shape (N,3)
			Quadrature weights corresponding to the current values in J_dict at points in pts.
		fld_type : str, optional, default "E"
			Selects electric ("E") or magnetic ("H") field.
		out : ndarray of complex of shape (n_angles, 4)
			If provided, the observations will be written to it.
			Otherwise a new array will be allocated.
		
		Returns
		-------
		out : ndarray of complex of shape (n_angles, 4)
			The populated farfield observations.
		"""
		if out is None:
			out = np.zeros( (self.n_angles,4), dtype=np.complex128 )

		for exc_str in self.exc_inds:
			self.update_observation( k, exc_str, J_dict[exc_str][:,:], pts, wts, fld_type, out )

		return out

	def update_observation( self, k, exc_str, J, pts, wts, fld_type="E", out=None ):
		"""Evaluates the farfield from a single excitation.
		
		Parameters
		----------
		k : float
			Wavenumber (2 pi / wavelength).
		exc_str : str
			The string representation of the excitation which induced the current.
		J : complex of shape (N,3)
			Currents induced by the excitation.
		pts : np.ndarray of float shape (N,3)
			Quadrature points corresponding to the current values in J_dict.
		wts : np.ndarray of float shape (N,3)
			Quadrature weights corresponding to the current values in J_dict at points in pts.
		fld_type : str, optional, default "E"
			Selects electric ("E") or magnetic ("H") field.
		out : ndarray of complex of shape (n_angles, 4)
			If provided, the observations will be written to it.
			Otherwise a new array will be allocated.
		
		Returns
		-------
		out : ndarray of complex of shape (n_angles, 4)
			The populated farfield observations.
		"""
		if fld_type == "E":
			fld_evaluator = EM.E_farfield
		elif fld_type == "H":
			fld_evaluator = EM.H_farfield
		else:
			raise ValueError(f"Invalid value for fld_type, {fld_type}, must be 'E' or 'H'.")
		if out is None:
			out = np.zeros( (self.n_angles,4), dtype=np.complex128 )

		for i in self.exc_inds[exc_str]:
			i_ang = i//2
			i_coord = i%2

			obs_x_ang, obs_z_ang = self.angles[ i_ang, : ]
			obs_dir = Geometry.x_angle_z_angle_to_dir( obs_x_ang, obs_z_ang )
			tmp_ff = fld_evaluator( obs_dir, k, J, pts, wts )
			ff_x, ff_z = EM.projected_farfield( self.angles[i_ang,:].reshape((1,2)), tmp_ff.reshape((1,3)) )

			out[ i_ang, 2*i_coord + 0 ] += ff_x
			out[ i_ang, 2*i_coord + 1 ] += ff_z

		return out




class BistaticDescriptor :
	"""Descriptor for a bistatic far‑field sweep, where the transmitter and receiver are at different positions.

	Attributes
	----------
	type_string : str
	    Identifier used when serialising (always "bistatic_sweep").
	n_bistatic : int
	    Class‑level counter of how many bistatic descriptors have been created.
	    Used for default labeling.
	"""
	type_string = "bistatic_sweep"
	n_bistatic=0

	def from_dict( d ):
		"""Construct a BistaticDescriptor from a JSON‑compatible dictionary.

		Parameters
		----------
		d : dict
		    Dictionary containing:
		    - ``x_angles``, ``z_angles`` : lists of observation angles.
		    - ``angle_units`` : ``"radians"`` or ``"degrees"`` (default ``"radians"``).
		    - ``excitation`` : sub‑dict with ``x_angle``, ``z_angle``, and optional ``angle_units``
		      specifying the incident (transmitter) direction.
		    - ``label`` : optional human‑readable label for the sweep.

		Returns
		-------
		BistaticDescriptor
		    A new instance populated from the dictionary.

		Raises
		------
		ValueError
		    If ``angle_units`` is not ``"radians"`` or ``"degrees"``.
		"""
		BistaticDescriptor.n_bistatic += 1
		label = d.get( "label", str(BistaticDescriptor.n_bistatic) )

		xz_angles = []
		for x,z in zip(d["x_angles"],d["z_angles"]):
			xz_angles.append([x,z])
		xz_angles = np.vstack( xz_angles )

		units = d.get( "angle_units", "radians" )
		if not units in ["radians","degrees"]:
			raise ValueError(f"Invalid angle units {units}.")

		if units == "degrees":
			xz_angles = np.deg2rad( xz_angles, out=xz_angles )

		# get incident angles
		x_in = d["excitation"]["x_angle"]
		z_in = d["excitation"]["z_angle"]

		units = d["excitation"].get( "angle_units", "radians" )
		if not units in ["radians","degrees"]:
			raise ValueError(f"Invalid angle units {units}.")

		if units == "degrees":
			(x_in,z_in) = np.deg2rad(( x_in, z_in ))

		return BistaticDescriptor( x_in, z_in, xz_angles, label )


	def __init__( self, x_in, z_in, xz_angles, label ):
		"""Initialise a BistaticDescriptor.

		Parameters
		----------
		x_in : float
		    Incident angle from the x‑axis (radians).
		z_in : float
		    Incident angle from the z‑axis (radians).
		xz_angles : np.ndarray
		    Observation angle pairs (shape (N, 2)) in radians.
		label : str
		    Human‑readable label for the sweep.

		The constructor stores the incident angles, observation angles, and label.
		It also creates the plane‑wave excitations for the incident direction and
		builds an index mapping from each excitation string to its integer index.
		"""
		self.x_in = x_in
		self.z_in = z_in
		self.angles = xz_angles
		self.label = label

		excs = self.get_excitations()
		self.exc_inds = { str(e) : i for i, e in enumerate(excs) }




	def to_dict( self ):
		"""Serialise the descriptor to a JSON‑compatible dictionary.

		All angles are converted to degrees before writing.

		Returns
		-------
		dict
		    Dictionary with keys ``type``, ``label``, ``x_angles``, ``z_angles``,
		    ``angle_units`` (``"degrees"``), and ``excitation`` (a sub‑dict with
		    ``x_angle``, ``z_angle``, and ``angle_units``).
		"""
		d = {
			"type" : BistaticDescriptor.type_string,
			"label" : self.label,
			"x_angles" : list( np.rad2deg( self.angles[:,0] ) ),
			"z_angles" : list( np.rad2deg( self.angles[:,1] ) ),
			"angle_units" : "degrees",
			"excitation" : {
				"x_angle" : np.rad2deg( self.x_in ),
				"z_angle" : np.rad2deg( self.z_in ),
				"angle_units" : "degrees"
			}
		}

		return d

	@property
	def n_angles(self):
		"""Number of observation angles
		"""
		return len(self.angles)

	@property
	def incident_angles(self):
		"""Returns the angles defining the excitation for this sweep.
		
		Returns
		----------
		x_in : float
		    Incident angle from the x‑axis (radians).
		z_in : float
		    Incident angle from the z‑axis (radians).
		"""
		return self.x_in, self.z_in

	def get_excitations( self ):
		"""Creates two plane‑wave excitations (one x-angle‑polarised, one z‑angle-polarised)
		in the direction by the excitation x and z angles.
		
		Returns
		-------
		excs : list of 2 PlanewaveDescriptors
			The x and z polarized planewave excitations.
		"""
		pw_x_ang = self.x_in + np.pi
		pw_z_ang = np.pi - self.z_in
		return [ PlanewaveDescriptor( pw_x_ang, pw_z_ang, -1.0, 0.0), PlanewaveDescriptor( pw_x_ang, pw_z_ang, 0.0, 1.0) ]

	def compute_observation( self, k, J_dict, pts, wts, fld_type="E", out=None ):
		"""Evaluates the far‑field for all excitations.
		
		Parameters
		----------
		k : float
			Wavenumber (2 pi / wavelength).
		J_dict : dict
			Dictionary of currents induced by each excitation.
			The keys should be the string representation of each of this object's excitations
			and the value should be an ndarray of complex of shape (N,3).
		pts : np.ndarray of float shape (N,3)
			Quadrature points corresponding to the current values in J_dict.
		wts : np.ndarray of float shape (N,3)
			Quadrature weights corresponding to the current values in J_dict at points in pts.
		fld_type : str, optional, default "E"
			Selects electric ("E") or magnetic ("H") field.
		out : ndarray of complex of shape (n_angles, 4)
			If provided, the observations will be written to it.
			Otherwise a new array will be allocated.
		
		Returns
		-------
		out : ndarray of complex of shape (n_angles, 4)
			The populated farfield observations.
		"""
		if out is None:
			out = np.zeros( (self.n_angles,4), dtype=np.complex128 )

		for exc_str in self.exc_inds:
			self.update_observation( k, exc_str, J_dict[exc_str][:,:], pts, wts, fld_type, out )

		return out

	def update_observation( self, k, exc_str, J, pts, wts, fld_type="E", out=None ):
		"""Evaluates the farfield from a single excitation.
		
		Parameters
		----------
		k : float
			Wavenumber (2 pi / wavelength).
		exc_str : str
			The string representation of the excitation which induced the current.
		J : complex of shape (N,3)
			Currents induced by the excitation.
		pts : np.ndarray of float shape (N,3)
			Quadrature points corresponding to the current values in J_dict.
		wts : np.ndarray of float shape (N,3)
			Quadrature weights corresponding to the current values in J_dict at points in pts.
		fld_type : str, optional, default "E"
			Selects electric ("E") or magnetic ("H") field.
		out : ndarray of complex of shape (n_angles, 4)
			If provided, the observations will be written to it.
			Otherwise a new array will be allocated.
		
		Returns
		-------
		out : ndarray of complex of shape (n_angles, 4)
			The populated farfield observations.
		"""
		if fld_type == "E":
			fld_evaluator = EM.E_farfield
		elif fld_type == "H":
			fld_evaluator = EM.H_farfield
		else:
			raise ValueError(f"Invalid value for fld_type, {fld_type}, must be 'E' or 'H'.")
		if out is None:
			out = np.zeros( (self.n_angles,4), dtype=np.complex128 )
		tmp_ffs = np.zeros( (self.n_angles,3), dtype=np.complex128 )

		exc_i = self.exc_inds[exc_str]

		for i, (obs_x_ang, obs_z_ang) in enumerate(self.angles):
			obs_dir = Geometry.x_angle_z_angle_to_dir( obs_x_ang, obs_z_ang )
			tmp_ffs[i,:] = fld_evaluator( obs_dir, k, J, pts, wts )

		ff_x, ff_z = EM.projected_farfield( self.angles, tmp_ffs )
		out[:,0 + 2*exc_i] += ff_x
		out[:,1 + 2*exc_i] += ff_z

		return out





class TrajectoryDescriptor :
	"""Descriptor for a far‑field sweep where each point has its own unique
	incident and observation angle pair (a trajectory through angle space).

	Unlike ``MonostaticDescriptor`` (incident == observation) or
	``BistaticDescriptor`` (fixed incident, sweep of observation angles),
	each entry in a trajectory sweep independently specifies both the
	transmitter direction (``in_x``, ``in_z``) and the receiver direction
	(``out_x``, ``out_z``).

	Attributes
	----------
	type_string : str
	    Identifier used when serialising (always ``"trajectory"``).
	n_trajectory : int
	    Class‑level counter of how many trajectory descriptors have been created.
	"""
	type_string = "trajectory"
	n_trajectory=0

	def from_dict( d ):
		"""Construct a TrajectoryDescriptor from a JSON‑compatible dictionary.

		Parameters
		----------
		d : dict
		    Dictionary containing:
		    - ``in_x_angles``, ``in_z_angles`` : lists of incident angle values.
		    - ``out_x_angles``, ``out_z_angles`` : lists of observation angle values.
		    - ``angle_units`` : ``"radians"`` or ``"degrees"`` (default ``"radians"``).
		    - ``label`` : optional human‑readable label.

		Returns
		-------
		TrajectoryDescriptor
		    A new instance populated from the dictionary.

		Raises
		------
		ValueError
		    If ``angle_units`` is not ``"radians"`` or ``"degrees"``.
		"""
		TrajectoryDescriptor.n_trajectory += 1
		label = d.get( "label", str(TrajectoryDescriptor.n_trajectory) )

		xzxz_angles = []
		for x_in,z_in, x_out,z_out in zip(d["in_x_angles"],d["in_z_angles"],d["out_x_angles"],d["out_z_angles"]):
			xzxz_angles.append([x_in,z_in,x_out,z_out])
		xzxz_angles = np.vstack( xzxz_angles )

		units = d.get( "angle_units", "radians" )
		if not units in ["radians","degrees"]:
			raise ValueError(f"Invalid angle units {units}.")

		if units == "degrees":
			xzxz_angles = np.deg2rad( xzxz_angles, out=xzxz_angles )

		return TrajectoryDescriptor( xzxz_angles, label )


	def __init__( self, xzxz_angles, label ):
		"""Initialise a TrajectoryDescriptor.

		Parameters
		----------
		xzxz_angles : np.ndarray
		    Array of shape (N, 4) where each row is
		    ``[in_x, in_z, out_x, out_z]`` in radians.
		label : str
		    Human‑readable label for the sweep.

		Notes
		-----
		The constructor also generates the plane‑wave excitations from the
		incident angles and builds an index mapping from excitation string
		to its integer index.
		"""
		self.label = label
		self.angles=xzxz_angles

		excs = self.get_excitations()
		
		# Map each unique excitation to a list of its indices
		self.exc_inds = {}
		for i, e in enumerate(excs):
			e_str = str(e)
			if e_str not in self.exc_inds:
				self.exc_inds[e_str] = []
			self.exc_inds[e_str].append(i)


	def to_dict( self ):
		"""Serialise the descriptor to a JSON‑compatible dictionary.

		All angles are converted to degrees before writing.

		Returns
		-------
		dict
		    Dictionary with keys ``type``, ``label``,
		    ``in_x_angles``, ``in_z_angles``, ``out_x_angles``, ``out_z_angles``,
		    and ``angle_units`` (``"degrees"``).
		"""
		d = {
			"type" : TrajectoryDescriptor.type_string,
			"label" : self.label,
			"in_x_angles" : list( np.rad2deg( self.angles[:,0] ) ),
			"in_z_angles" : list( np.rad2deg( self.angles[:,1] ) ),
			"out_x_angles" : list( np.rad2deg( self.angles[:,2] ) ),
			"out_z_angles" : list( np.rad2deg( self.angles[:,3] ) ),
			"angle_units" : "degrees"
		}

		return d


	@property
	def n_angles(self):
		"""Number of angle pairs in the trajectory.

		Returns
		-------
		int
		    Length of the internal ``angles`` array.
		"""
		return len(self.angles)

	def get_excitations( self ):
		"""Generate plane‑wave excitations from the incident angles.

		For each row in ``self.angles``, two excitations are created from the
		incident angles (columns 0 and 1): one x‑polarised and one z‑polarised.

		Returns
		-------
		list[PlanewaveDescriptor]
		    Two excitations per trajectory point (2N total).
		"""
		excs=[]

		for x,z in self.angles[:,:2]:
			x_ang = x + np.pi
			z_ang = np.pi - z

			excs.append( PlanewaveDescriptor( x_ang, z_ang, -1.0, 0.0 ) )
			excs.append( PlanewaveDescriptor( x_ang, z_ang, 0.0, 1.0 ) )

		return excs


	def compute_observation( self, k, J_dict, pts, wts, fld_type="E", out=None ):
		"""Evaluate the far‑field observation for all excitations in the trajectory.

		Parameters
		----------
		k : float
		    Wavenumber (2π / wavelength).
		J_dict : dict
		    Mapping from excitation string to current density array of shape (N, 3).
		pts : np.ndarray of shape (N, 3)
		    Quadrature points.
		wts : np.ndarray of shape (N, 3)
		    Quadrature weights.
		fld_type : {"E", "H"}, optional
		    Selects electric (default) or magnetic far‑field evaluator.
		out : np.ndarray of shape (n_angles, 4), optional
		    Pre‑allocated output array; created if not provided.

		Returns
		-------
		np.ndarray of shape (n_angles, 4)
		    Complex far‑field observations.
		"""
		if out is None:
			out = np.zeros( (self.n_angles,4), dtype=np.complex128 )

		for exc_str in self.exc_inds:
			self.update_observation( k, exc_str, J_dict[exc_str][:,:], pts, wts, fld_type, out )

		return out

	def update_observation( self, k, exc_str, J, pts, wts, fld_type="E", out=None ):
		"""Update the observation matrix for a single excitation.

		Uses the **output** angles (columns 2 & 3 of ``self.angles``) for the
		observation direction, which distinguishes this from
		``MonostaticDescriptor.update_observation``.

		Parameters
		----------
		k : float
		    Wavenumber.
		exc_str : str
		    String identifier of the excitation (key in ``self.exc_inds``).
		J : np.ndarray of shape (N, 3)
		    Current density induced by this excitation.
		pts : np.ndarray of shape (N, 3)
		    Quadrature points.
		wts : np.ndarray of shape (N, 3)
		    Quadrature weights.
		fld_type : {"E", "H"}, optional
		    Selects electric (default) or magnetic far‑field evaluator.
		out : np.ndarray of shape (n_angles, 4), optional
		    Output array to accumulate results into; created if ``None``.

		Returns
		-------
		np.ndarray of shape (n_angles, 4)
		    The updated output array.

		Raises
		------
		ValueError
		    If ``fld_type`` is not ``"E"`` or ``"H"``.
		"""
		if fld_type == "E":
			fld_evaluator = EM.E_farfield
		elif fld_type == "H":
			fld_evaluator = EM.H_farfield
		else:
			raise ValueError(f"Invalid value for fld_type, {fld_type}, must be 'E' or 'H'.")
		if out is None:
			out = np.zeros( (self.n_angles,4), dtype=np.complex128 )

		for i in self.exc_inds[exc_str] :
			i_ang = i//2
			i_coord = i%2

			obs_x_ang, obs_z_ang = self.angles[ i_ang, 2: ]
			obs_dir = Geometry.x_angle_z_angle_to_dir( obs_x_ang, obs_z_ang )
			tmp_ff = fld_evaluator( obs_dir, k, J, pts, wts )
			ff_x, ff_z = EM.projected_farfield( self.angles[i_ang,2:].reshape((1,2)), tmp_ff.reshape((1,3)) )

			out[ i_ang, 2*i_coord + 0 ] += ff_x
			out[ i_ang, 2*i_coord + 1 ] += ff_z

		return out



# TODO
class SuperpositionDescriptor :
	type_string = "superposition_farfield"

	def __init__( self, xz_angles, excitation_indices ):
		self.angles=xz_angles.copy()
		self.excitation_list=excitation_indices.copy()




def get_case_settings( user_inputs ):
	"""Extracts basic run case parameters from input dictionary
	
	Parameters
	----------
	user_inputs : dict
		Dictionary returned by read_input_file.
	
	Returns
	-------
	mesh_filename : str
		Path the the mesh file.
	freq : float
		Frequency of the simulation in Hz.
	output : str
		Path to outputs.
	"""
	mesh_filename = user_inputs["mesh_filename"]
	freq = user_inputs["frequency"]
	output = user_inputs["output"]

	return mesh_filename, freq, output


valid_observation_types = { i.type_string : i for i in [ MonostaticDescriptor, BistaticDescriptor, TrajectoryDescriptor ] }

def get_observations( user_inputs ):
	"""Parse and instantiate all observation descriptors from an input dictionary.

	Iterates over the ``"observations"`` list in ``user_inputs``, looks up
	the appropriate descriptor class by its ``"type"`` string, and delegates
	construction to that class's ``from_dict`` factory method.  Results are
	grouped by observation type.

	Parameters
	----------
	user_inputs : dict
	    Dictionary returned by ``read_input_file``.  Must contain an
	    ``"observations"`` key whose value is a list of dicts, each with at
	    least a ``"type"`` key matching one of the valid observation type
	    strings (e.g. ``"monostatic_sweep"``, ``"bistatic_sweep"``,
	    ``"superposition_farfield"``).

	Returns
	-------
	dict
	    A dictionary keyed by observation type string.  Each value is a list
	    of the corresponding descriptor objects constructed from the input,
	    e.g.::

	        {
	            "monostatic_sweep": [MonostaticDescriptor, ...],
	            "bistatic_sweep":   [BistaticDescriptor, ...],
	        }

	Raises
	------
	ValueError
	    If an observation dict contains an unrecognised ``"type"`` string.
	"""
	observations={}

	for obs in user_inputs["observations"]:
		obs_type = valid_observation_types.get( obs["type"], None )

		if obs_type is None:
			raise ValueError(f"Unknown observation type in input file: {obs['type']}")

		if not obs_type.type_string in observations:
			observations[ obs_type.type_string ] = []

		observations[ obs_type.type_string ].append( obs_type.from_dict( obs ) )

	return observations


from .hmath.clustering import SeparableAdmissibility, DenseAdmissibility
from .IPO import IPO_Admissibility

valid_admissibility_types = { i.type_string : i for i in [ SeparableAdmissibility, IPO_Admissibility, DenseAdmissibility ] }

def get_admissibility( user_inputs ):
	"""Get the admissibility evaluator from the user inputs.

	Parameters
	----------
	user_inputs : dict
	    Dictionary returned by ``read_input_file``.

	Returns
	-------
	admissibility_eval : Admissibility
	    An instance of an admissible evaluator, e.g. ACA, IPO, Dense.

	Raises
	------
	ValueError
	    If an unknown admissibility type is encountered.
	"""
	admissibility_inputs = user_inputs.get( "admissibility", {"type":"ACA","settings":{}} )
	type_string = admissibility_inputs.get( "type", "ACA" )
	settings_dict = admissibility_inputs.get( "settings", admissibility_inputs )

	admissibility_type = valid_admissibility_types.get( type_string, None )
	if admissibility_type is None:
		raise ValueError(f"Unknown admissibility type: {type_string}")

	admissibility_eval = admissibility_type( **settings_dict )

	return admissibility_eval



class InputWriter :
	"""Builds and writes an EMPy JSON input file.

	Provides a programmatic interface for constructing an input file from
	scratch by accumulating case settings and observation descriptors, then
	serialising everything to a JSON file readable by ``read_input_file``.

	Attributes
	----------
	settings_dict : dict
	    Internal dictionary that accumulates all settings and observations
	    before being written to disk.
	"""
	def __init__( self, mesh_filename, freq, output ):
		"""Initialise an InputWriter with basic case settings.

		Parameters
		----------
		mesh_filename : str or None
		    Path to the mesh file. Skipped if ``None``.
		freq : float or None
		    Excitation frequency in Hz. Skipped if ``None``.
		output : str or None
		    Base name for output files. Skipped if ``None``.
		"""
		self.settings_dict = {}
		if mesh_filename is not None:
			self.settings_dict["mesh_filename"] = mesh_filename
		if freq is not None:
			self.settings_dict["freq"] = freq
		if output is not None:
			self.settings_dict["output"] = output

		self.settings_dict["observations"] = []

	def add_observation( self, obs ):
		"""Append an observation descriptor to the input file.

		Parameters
		----------
		obs : MonostaticDescriptor | BistaticDescriptor | TrajectoryDescriptor
		    Any observation descriptor that implements a ``to_dict()`` method.
		"""
		self.settings_dict["observations"].append( obs.to_dict() )

	def write( self, filename ):
		"""Serialise the accumulated settings to a JSON file.

		Parameters
		----------
		filename : str
		    Path of the output JSON file to create or overwrite.
		"""
		with open( filename, "w" ) as f:
			json.dump( self.settings_dict )















