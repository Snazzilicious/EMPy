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
	# add fourth vertex for tet
	vertices_4 = np.append(vertices, [[0.0, 0.0, 1.0]], axis=0)

	tets = np.array([[0, 1, 2, 3]])
	tet_labels = np.array([2])
	groupnames = ["g0", "g1", "g2"]
	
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

def test_legacy_vtk(tmp_path):
	# Create mixed mesh
	vertices = np.array([
		[0.0, 0.0, 0.0],
		[1.0, 0.0, 0.0],
		[0.0, 1.0, 0.0],
		[0.0, 0.0, 1.0]
	])
	tris = np.array([[0, 1, 2]])
	tri_labels = np.array([0])
	tets = np.array([[0, 1, 2, 3]])
	tet_labels = np.array([2])
	
	mesh = mu.Mesh(vertices, tris=tris, tri_labels=tri_labels, tets=tets, tet_labels=tet_labels)
	
	# Prepare file path
	vtk_file = tmp_path / "test_mesh.vtk"
	
	# Write using write_legacy_vtk
	# We pass CellEntityIds in element_scalars so it gets loaded back as labels
	element_scalars = {
		"CellEntityIds": np.concatenate([mesh.tri_labels, mesh.tet_labels])
	}
	mu.write_legacy_vtk(str(vtk_file), mesh, element_scalars=element_scalars)
	
	# Load back using load_legacy_vtk
	loaded_mesh = mu.load_legacy_vtk(str(vtk_file))
	
	# Assertions
	assert loaded_mesh.num_vertices == mesh.num_vertices
	assert np.allclose(loaded_mesh.vertices, mesh.vertices)
	
	assert loaded_mesh.num_tris == mesh.num_tris
	assert np.array_equal(loaded_mesh.tris, mesh.tris)
	assert np.array_equal(loaded_mesh.tri_labels, mesh.tri_labels)
	
	assert loaded_mesh.num_tets == mesh.num_tets
	assert np.array_equal(loaded_mesh.tets, mesh.tets)
	assert np.array_equal(loaded_mesh.tet_labels, mesh.tet_labels)
	
	# groupnames are generated from unique labels [0, 2] -> ['0', '2']
	assert loaded_mesh.groupnames == ["0", "2"]

def test_obj(tmp_path):
	# Create a triangle mesh with groups
	vertices = np.array([
		[0.0, 0.0, 0.0],
		[1.0, 0.0, 0.0],
		[0.0, 1.0, 0.0],
		[1.0, 1.0, 0.0]
	])
	tris = np.array([
		[0, 1, 2],
		[1, 3, 2]
	])
	tri_labels = np.array([0, 1])
	groupnames = ["groupA", "groupB"]
	
	mesh = mu.Mesh(vertices, tris=tris, tri_labels=tri_labels, groupnames=groupnames)
	
	# Path for temp obj file
	obj_file = tmp_path / "test_mesh.obj"
	
	# Write OBJ
	mu.write_obj(str(obj_file), mesh)
	
	# Load OBJ back
	loaded_mesh = mu.load_obj(str(obj_file))
	
	# Assertions
	assert loaded_mesh.num_vertices == mesh.num_vertices
	assert np.allclose(loaded_mesh.vertices, mesh.vertices)
	
	assert loaded_mesh.num_tris == mesh.num_tris
	assert np.array_equal(loaded_mesh.tris, mesh.tris)
	assert np.array_equal(loaded_mesh.tri_labels, mesh.tri_labels)
	
	# OBJ loader extracts groupnames from the file
	assert loaded_mesh.groupnames == mesh.groupnames

def test_geo(tmp_path):
	# Create a triangle mesh
	vertices = np.array([
		[0.0, 0.0, 0.0],
		[1.0, 0.0, 0.0],
		[0.0, 1.0, 0.0],
		[1.0, 1.0, 0.0]
	])
	tris = np.array([
		[0, 1, 2],
		[1, 3, 2]
	])
	tri_labels = np.array([0, 1])
	
	mesh = mu.Mesh(vertices, tris=tris, tri_labels=tri_labels)
	
	# Path for temp geo file
	geo_file = tmp_path / "test_mesh.geo"
	
	# Write GEO
	mu.write_geo(str(geo_file), mesh)
	
	# Load GEO back
	loaded_mesh = mu.load_geo(str(geo_file))
	
	# Assertions
	assert loaded_mesh.num_vertices == mesh.num_vertices
	assert np.allclose(loaded_mesh.vertices, mesh.vertices)
	
	assert loaded_mesh.num_tris == mesh.num_tris
	assert np.array_equal(loaded_mesh.tris, mesh.tris)
	assert np.array_equal(loaded_mesh.tri_labels, mesh.tri_labels)
