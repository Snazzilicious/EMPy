
import numpy as np
import sys

sys.path.insert( 0, "/home/iholloway/" )
import EMPy as ep



class FirstHitPO :
	def __init__( self, mesh_filename ):
		vertices, faces, _, _ = ep.Mesh.load_by_extension( mesh_filename )
		self.centroids = ep.Mesh.get_centroids( vertices, faces )
		self.normals, _,_, self.areas = ep.Mesh.local_basis_areas( vertices, faces )
		
	def get_fld( self, frequency_list, angles, angle_units="radians" ):
		
		if not hasattr( frequency_list, "__iter__" ):
			frequency_list = [ frequency_list ]
		if angle_units == "degrees":
			angles = np.deg2rad( angles )
		
		flds = np.zeros( np.shape(frequency_list) + angles.shape, dtype=np.complex128 )
		
		for i_ang, ( x_in, z_in, x_out, z_out ) in enumerate(angles):
			obs = ep.Inputs.BistaticDescriptor( x_in, z_in, np.array([ x_out, z_out ]).reshape((1,2)), "" )
			
			for e in obs.get_excitations():
				illuminated = ep.IPO.is_illuminated_pw( e.direction, self.normals )
				
				for i_freq, freq in enumerate(frequency_list):
					
					w = ep.EM.omega_from_Hz( freq )
					k = ep.EM.k_from_omega( w )
					
					J = ep.POSBR.PO_current_from_E( e.direction, e( self.centroids, k ), self.normals )
					J = ( J.T * illuminated ).T
					
					obs.update_observation( k, str(e), J, self.centroids, self.areas, out=flds[ i_freq, i_ang, : ].reshape((1,4)) )
		
		return np.squeeze( flds )
		
