
import numpy as np
import sys
import EMPy as ep

mesh_filename = sys.argv[1]

vertices, faces, groups, gnames = ep.Mesh.load_by_extension( mesh_filename )
print(f"Number of faces: {len(faces)}")

labels=np.zeros(len(faces),dtype=np.int32)
for i,g in enumerate(groups):
    for j in g:
        labels[j]=i

normals,_,_,_=ep.Mesh.local_basis_areas( vertices, faces )


freq = 400e6
w = ep.EM.omega_from_Hz( freq )
k = ep.EM.k_from_omega( w )

centroids = ep.Mesh.get_centroids( vertices, faces )
xwave = np.real( ep.EM.planewave( k, np.array([1.0,0.0,0.0]), np.array([1.0,0.0,0.0]), centroids )[:,0] )
ywave = np.real( ep.EM.planewave( k, np.array([0.0,1.0,0.0]), np.array([1.0,0.0,0.0]), centroids )[:,0] )
zwave = np.real( ep.EM.planewave( k, np.array([0.0,0.0,1.0]), np.array([1.0,0.0,0.0]), centroids )[:,0] )


ep.Mesh.write_vtk( "labelled_mesh.vtk", vertices, faces, face_values={"labels":labels, "normals":normals, "xwave" : xwave, "ywave" : ywave, "zwave" : zwave })

