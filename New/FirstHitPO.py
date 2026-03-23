
import numpy as np
import sys

sys.path.insert( 0, "/home/iholloway/" )
import EMPy as ep



class FirstHitPO :
    """Class to calculate the scattering of electromagnetic waves off a model.
    This class is designed for 'on demand' calculation of RCS values as opposed
    to precomputing and retrieving from a database.
    
    Attributes
    ----------
    centroids : ndarray shape( N, 3 )
        Evaluation points on the mesh.
    normals : ndarray shape ( N, 3 )
        Normal unit vector for each triangle in the mesh.
    areas : array_like of floats
        Area of each triangle in the mesh.
    
    Example usage
    -------------
    >>> import EMPy as ep
    >>> import FirstHitPO
    >>>
    >>> fld_calc = FirstHitPO.FirstHitPO( "/path/to/model.obj" )
    >>>
    >>> angles = np.vstack([[ 80.0,0.0, 110.0,10.0 ], [ 90.0,10.0, 100.0,20.0 ], [ 100.0,20.0, 85.0,45.0 ]])
    >>> scattered_components = fld_calc.get_fld( angles )
    >>> 
    >>> # get scattered E fields
    >>> for i in range(n_angles):
    >>>     in_basis = ep.Geometry.spherical_basis_vectors( angles[i,0], angles[i,1], "degrees" )
    >>>     out_basis = ep.Geometry.spherical_basis_vectors( angles[i,2], angles[i,3], "degrees" )
    >>>
    >>>     E_spherical = in_basis[:,1:].T.dot( E_in[i] )
    >>>     out_components = E_spherical[0]*scattered_components[i,:2] + E_spherical[1]*scattered_components[i,2:]
    >>>     E_out[i] = out_basis[:,1:].dot( out_components )
    """
    
    def __init__( self, mesh_filename ):
        """Initialize self. The user must provide a mesh of triangles defining the model.
        The object is assumed to be PEC.
        
        Arguments
        ---------
        mesh_filename : string, optional
            Path to the mesh file for the model.
        """
        vertices, faces, _, _ = ep.Mesh.load_by_extension( mesh_filename )
        self.centroids = ep.Mesh.get_centroids( vertices, faces )
        self.normals, _,_, self.areas = ep.Mesh.local_basis_areas( vertices, faces )
        
    def get_fld( self, freq_list, in_and_out_angles, angle_units="degrees" ):
        """Computes the farfield scattered by the object in the specified directions
        when excited by a planewave in the specified directions.
        Supports multiple excitation-observation angle pairs.
        Computes results for all frequencies in the freq_list passed to the constructor.
        
        Arguments
        ---------
        freq_list : array_like of floats
            All of the frequencies in MHz for which to compute scattering.
        in_and_out_angles : ndarray of floats with shape ( num_angle_pairs, 4 )
            The angles in spherical coordinates defining the orientations for each field to compute.
            The first two angles, in_and_out_angles[i,:2], are the excitation angles defining the direction
            _from which_ a planewave excites the model.
            The second angles, in_and_out_angles[i,2:], define the direction _in which_ the field is scattered,
            or equivalently _from which_ the field is observed.
            Within each pair of angles, the first is measured from the x axis and the second from the z axis.
        angle_units : string, optional
            The units in which in_and_out_angles is specified, either 'degrees' (default) or 'radians'.
        
        Returns
        -------
        flds : ndarray of complex with shape ( num_angle_pairs, len(freq_list), 4 )
            The fields corresponding to each excitation-observation pair.
                The field is organized by components with respect to the unit basis on the unit sphere.
            The values RCSs[ i, j, : ] are respectively the xin-xout, xin-zout, zin-xout, zin-zout components
            of the complex field due to the excitation in direction from in_and_out_angles[i],
            scattered in the observation direction from in_and_out_angles[i], at the frequency freq_list[j].
                The nomenclature 'xin' refers to the excitation planewave having a unit polaization
            in the x-angle direction. 'zin' refers to a unit polarization in the z-angle direction.
            The nomenclature 'xout' refers to the component of the scattered farfield in x-angle direction
            and 'zout' refers to the component in the z-angle direction.
        """
        
        if not hasattr( freq_list, "__iter__" ):
            freq_list = [ freq_list ]
        if angle_units == "degrees":
            in_and_out_angles = np.deg2rad( in_and_out_angles )
        
        flds = np.zeros( np.shape(freq_list) + in_and_out_angles.shape, dtype=np.complex128 )
        
        for i_ang, ( x_in, z_in, x_out, z_out ) in enumerate(in_and_out_angles):
            obs = ep.Inputs.BistaticDescriptor( x_in, z_in, np.array([ x_out, z_out ]).reshape((1,2)), "" )
            
            for e in obs.get_excitations():
                illuminated = ep.IPO.is_illuminated_pw( e.direction, self.normals )
                
                for i_freq, freq in enumerate(freq_list):
                    
                    w = ep.EM.omega_from_Hz( freq * 1e6 ) # frequencies are specified in MHz
                    k = ep.EM.k_from_omega( w )
                    
                    J = ep.POSBR.PO_current_from_E( e.direction, e( self.centroids, k ), self.normals )
                    J = ( J.T * illuminated ).T
                    
                    obs.update_observation( k, str(e), J, self.centroids, self.areas, out=flds[ i_freq, i_ang, : ].reshape((1,4)) )
        
        return np.squeeze( flds )
        
