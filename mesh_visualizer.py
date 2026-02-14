
import numpy as np
import sys
import EMPy as ep

mesh_filename = sys.argv[1]

vertices, faces, groups, gnames = ep.Mesh.load_by_extension( mesh_filename )

labels=np.zeros(len(faces),dtype=np.int32)
for i,g in enumerate(groups):
    for j in g:
        labels[j]=i

normals,_,_,_=ep.Mesh.local_basis_areas( vertices, faces )

ep.Mesh.write_vtk( "labelled_mesh.vtk", vertices, faces, face_values={"labels":labels, "normals":normals})

