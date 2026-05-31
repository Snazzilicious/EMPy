from .. import MeshUtils as mu
import numpy as np

def test_mesh_class():
	# 1. Triangle mesh
	vertices = np.array([
		[0.0, 0.0, 0.0],
		[1.0, 0.0, 0.0],
		[0.0, 1.0, 0.0]
	])
	tris = np.array([[0, 1, 2]])
	
	mesh = mu.Mesh(vertices, tris=tris)
	assert mesh.num_vertices == 3
	assert mesh.num_tris == 1
	assert mesh.num_tets == 0
	assert mesh.num_elements == 1
	assert mesh.num_groups == 1
	assert mesh.groupnames == ["default"]
	assert np.array_equal(mesh.tri_labels, [0])
	assert mesh.tets is None
	assert mesh.tet_labels is None

	# 2. Tets mesh with custom group names and labels
	tets = np.array([[0, 1, 2, 3]])
	tet_labels = np.array([2])
	groupnames = ["g0", "g1", "g2"]
	
	# add fourth vertex for tet
	vertices_4 = np.append(vertices, [[0.0, 0.0, 1.0]], axis=0)
	
	mesh_tet = mu.Mesh(vertices_4, tets=tets, tet_labels=tet_labels, groupnames=groupnames)
	assert mesh_tet.num_vertices == 4
	assert mesh_tet.num_tris == 0
	assert mesh_tet.num_tets == 1
	assert mesh_tet.num_elements == 1
	assert mesh_tet.num_groups == 3
	assert mesh_tet.groupnames == ["g0", "g1", "g2"]
	assert np.array_equal(mesh_tet.tet_labels, [2])
	assert mesh_tet.tris is None
	assert mesh_tet.tri_labels is None

def test_legacy_vtk():
	pass
