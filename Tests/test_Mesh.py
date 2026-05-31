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

def test_remove_unused():
	# Create a mesh with unused vertices
	# Vertices: 0, 1, 2 are used by a triangle, 3 is unused, 4 is unused, 5, 6, 7, 8 are used by a tetrahedron
	vertices = np.array([
		[0.0, 0.0, 0.0],    # 0 (used by tri)
		[1.0, 0.0, 0.0],    # 1 (used by tri)
		[0.0, 1.0, 0.0],    # 2 (used by tri)
		[9.9, 9.9, 9.9],    # 3 (unused)
		[-9.9, -9.9, -9.9],  # 4 (unused)
		[0.0, 0.0, 1.0],    # 5 (used by tet)
		[1.0, 0.0, 1.0],    # 6 (used by tet)
		[0.0, 1.0, 1.0],    # 7 (used by tet)
		[0.0, 0.0, 2.0]     # 8 (used by tet)
	])
	tris = np.array([[0, 1, 2]])
	tri_labels = np.array([10])
	tets = np.array([[5, 6, 7, 8]])
	tet_labels = np.array([20])
	
	mesh = mu.Mesh(vertices, tris=tris, tri_labels=tri_labels, tets=tets, tet_labels=tet_labels)
	
	# Call remove_unused
	new_mesh = mu.remove_unused(mesh)
	
	# Expected vertices (compacted)
	expected_vertices = np.array([
		[0.0, 0.0, 0.0],
		[1.0, 0.0, 0.0],
		[0.0, 1.0, 0.0],
		[0.0, 0.0, 1.0],
		[1.0, 0.0, 1.0],
		[0.0, 1.0, 1.0],
		[0.0, 0.0, 2.0]
	])
	expected_tris = np.array([[0, 1, 2]])
	expected_tets = np.array([[3, 4, 5, 6]])
	
	assert new_mesh.num_vertices == 7
	assert np.allclose(new_mesh.vertices, expected_vertices)
	assert np.array_equal(new_mesh.tris, expected_tris)
	assert np.array_equal(new_mesh.tri_labels, tri_labels)
	assert np.array_equal(new_mesh.tets, expected_tets)
	assert np.array_equal(new_mesh.tet_labels, tet_labels)

def test_mirror():
	# Create a simple triangle mesh on the YZ boundary
	vertices = np.array([
		[0.0, 0.0, 0.0],  # 0
		[1.0, 0.0, 0.0],  # 1
		[0.0, 1.0, 0.0]   # 2
	])
	tris = np.array([[0, 1, 2]])
	tri_labels = np.array([5])
	
	mesh = mu.Mesh(vertices, tris=tris, tri_labels=tri_labels)
	
	# Mirror about YZ plane
	mirrored = mu.mirror("YZ", mesh)
	
	# Expected vertices: 
	# Original points: [0,0,0], [1,0,0], [0,1,0]
	# Mirrored point: [-1,0,0]
	expected_vertices = np.array([
		[0.0, 0.0, 0.0],
		[1.0, 0.0, 0.0],
		[0.0, 1.0, 0.0],
		[-1.0, 0.0, 0.0]
	])
	
	# Expected tris:
	# Original: [0, 1, 2]
	# Mirrored: [3, 0, 2]
	expected_tris = np.array([
		[0, 1, 2],
		[3, 0, 2]
	])
	expected_labels = np.array([5, 5])
	
	assert mirrored.num_vertices == 4
	assert np.allclose(mirrored.vertices, expected_vertices)
	assert np.array_equal(mirrored.tris, expected_tris)
	assert np.array_equal(mirrored.tri_labels, expected_labels)

	# Test mirror on XZ plane
	vertices_xz = np.array([
		[0.0, 0.0, 0.0],
		[0.0, 1.0, 0.0],
		[1.0, 0.0, 0.0]
	])
	mesh_xz = mu.Mesh(vertices_xz, tris=tris, tri_labels=tri_labels)
	mirrored_xz = mu.mirror("XZ", mesh_xz)
	expected_vertices_xz = np.array([
		[0.0, 0.0, 0.0],
		[0.0, 1.0, 0.0],
		[1.0, 0.0, 0.0],
		[0.0, -1.0, 0.0]
	])
	assert mirrored_xz.num_vertices == 4
	assert np.allclose(mirrored_xz.vertices, expected_vertices_xz)

	# Test mirror on XY plane
	vertices_xy = np.array([
		[0.0, 0.0, 0.0],
		[0.0, 0.0, 1.0],
		[1.0, 0.0, 0.0]
	])
	mesh_xy = mu.Mesh(vertices_xy, tris=tris, tri_labels=tri_labels)
	mirrored_xy = mu.mirror("XY", mesh_xy)
	expected_vertices_xy = np.array([
		[0.0, 0.0, 0.0],
		[0.0, 0.0, 1.0],
		[1.0, 0.0, 0.0],
		[0.0, 0.0, -1.0]
	])
	assert mirrored_xy.num_vertices == 4
	assert np.allclose(mirrored_xy.vertices, expected_vertices_xy)
