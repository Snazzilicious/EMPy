"""Functions for reading, writing, and processing meshes for simulation.

Conventions:
	0-based indexing
	Arrays of vertices are ndarrays with shape ( num_vertices, ndim ), where ndim=3 in almost all circumstances
	Arrays of homogeneous elements are ndarrays with shape ( num_elements, num_vertices ), where e.g. num_vertices=3 for triangles.
"""
import numpy as np
import regex as re


class Mesh :
	"""Mesh(vertices, tris=None, tri_labels=None, tets=None, tet_labels=None, groupnames=None)

	Container for discrete mesh data. Currently supports triangle and tetrahedron elements.

	Parameters
	----------
	vertices : ndarray of float64 with shape ( num_vertices, 3 )
		The xyz coordinates in space of the nodes in the mesh
	tris : ndarray of int64 with shape ( num_tris, 3 )
		The indices of mesh vertices defining each triangle in the mesh.
	tri_labels : array of int of length num_tris
		Group index of each triangle.
	tets : ndarray of int64 with shape ( num_tets, 4 )
		The indices of mesh vertices defining each tetrahedron in the mesh.
	tet_labels : array of int of length num_tets
		Group index of each tetrahedron.
	groupnames : list of string
		The names of each group.
	"""
	def __init__( self, vertices, tris=None, tri_labels=None, tets=None, tet_labels=None, groupnames=None ):
		self.vertices = vertices
		
		self.groupnames = groupnames
		if groupnames is None:
			self.groupnames = ["default"]
		
		self.tris = tris
		self.tri_labels = tri_labels
		if tris is not None and tri_labels is None:
			tri_labels = np.zeros( len(tris), dtype=np.int64 )
		
		self.tets = tets
		self.tet_labels = tet_labels
		if tets is not None and tet_labels is None:
			tet_labels = np.zeros( len(tets), dtype=np.int64 )
	
	@property
	def num_vertices(self):
		return len(self.vertices)
	
	@property
	def num_tris(self):
		return len(self.tris) if self.tris is not None else 0
	
	@property
	def num_tets(self):
		return len(self.tets) if self.tets is not None else 0
	
	@property
	def num_elements(self):
		return self.num_tris + self.num_tets
	
	@property
	def num_groups(self):
		return len(self.groupnames)


""" VTK Files
Vertex indices are 0-indexed in the file
"""

from re import search
	
def load_legacy_vtk( meshfilename ):
	"""Loads a mesh (vertices, triangles, tets, and mesh groups) from a legacy VTK file
	
	Arguments
		meshfilename : string
			Name of the legacy VTK file from which to load the mesh.
	
	Returns
		mesh : Mesh object
			Vertices, elements, labels, and group names.
	"""
	f=open(meshfilename, "r")

	mode = "FIND_POINTS"
	for line in f:
		if mode == "FIND_POINTS":
			
			m = search( "POINTS ([0-9]+)", line )
			if m is not None:
				n_vertices = int(m[1])
				vertices = np.zeros((n_vertices,3))
				i_vert=0
				mode = "GET_POINTS"
		
		elif mode == "GET_POINTS":
			
			vertices[i_vert,:] = [ float(x) for x in line.split() ]
			i_vert += 1
			if i_vert == n_vertices:
				mode = "FIND_CELLS"
			
		elif mode == "FIND_CELLS":
			
			m = search( "CELLS ([0-9]+)", line )
			if m is not None:
				n_cells = int(m[1])
				raw_cells=[None for _ in range(n_cells)]
				labels=np.zeros( n_cells, dtype=np.int64 )
				i_cell=0
				mode = "GET_CELLS"
		
		elif mode == "GET_CELLS":
			
			raw_cells[i_cell] = [int(x) for x in line.split()[1:]]
			i_cell += 1
			if i_cell == n_cells:
				mode = "FIND_CELL_TYPES"
		
		elif mode == "FIND_CELL_TYPES":
			
			m = search( "CELL_TYPES ([0-9]+)", line )
			if m is not None:
				if int(m[1]) != n_cells:
					raise AssertionError(f"Number of cell types does not match number of cells: {n_cells} vs {int(m[1])}")
			
				cell_types=np.zeros( n_cells, dtype=np.int64 )
				i_cell=0
				mode = "GET_CELL_TYPES"
		
		elif mode == "GET_CELL_TYPES":
			
			cell_types[i_cell] = int(line)
			i_cell += 1
			if i_cell == n_cells:
				mode = "FIND_LABELS"
				
		elif mode == "FIND_LABELS":
		
			if "CellEntityIds" in line:
				i_cell=0
				nskips = 1
				next_mode = "GET_LABELS"
				mode = "SKIP"
				
		elif mode == "GET_LABELS":
			
			labels[i_cell] = int(line)
			i_cell += 1
			if i_cell == n_cells:
				break
		
		elif mode == "SKIP":
			
			nskips -= 1
			if nskips == 0:
				mode = next_mode
		
		else:
			raise AssertionError(f"Invalid mode: {mode}")
			
	f.close()
	
	tris = None
	tri_labels = None
	cell_inds = np.where(cell_types==5)[0]
	if len(cell_inds) > 0:
		tris = np.vstack([ raw_cells[i] for i in cell_inds ])
		tri_labels = np.array([ labels[i] for i in cell_inds ])
	
	tets = None
	tet_labels = None
	cell_inds = np.where(cell_types==10)[0]
	if len(cell_inds) > 0:
		tets = np.vstack([ raw_cells[i] for i in cell_inds ])
		tet_labels = np.array([ labels[i] for i in cell_inds ])
	
	groupnames = None
	unique_labels = np.unique(labels)
	if len(unique_labels) > 1 :
		groupnames = [ str(i) for i in unique_labels ]

	
	return Mesh( vertices, tris=tris, tri_labels=tri_labels, tets=tets, tet_labels=tet_labels, groupnames=groupnames )


def write_legacy_vtk( filename, mesh, vertex_scalars={},vertex_vectors={}, element_scalars={},element_vectors={} ):
	"""Writes a mesh and fields defined on that mesh to legacy VTK format for e.g. visualization in Paraview.
	
	Arguments
		filename : string
			Name of the VTK file to which to write the mesh. Must include the extension.
		mesh : Mesh object
			Vertices, elements, labels, and group names.
		vertex_scalars : dictionary of field name : array of field data
			Scalar fields defined at the mesh vertices. The keys of the dictionary are the names of the fields.
			The values are arrays of one float value per mesh vertex.
		vertex_vectors : dictionary of field name : ndarray (n,3) of field data
			Vector fields defined at the mesh vertices. The keys of the dictionary are the names of the fields.
			The values are ndarrays of shape ( num_vertices, 3 ) of floats defining the field.
		element_scalars : dictionary of field name : array of field data
			Scalar fields defined on the mesh elements. The keys of the dictionary are the names of the fields.
			The values are arrays of one float value per mesh element.
		element_vectors : dictionary of field name : ndarray (n,3) of field data
			Vector fields defined on the mesh elements. The keys of the dictionary are the names of the fields.
			The values are ndarrays of shape ( num_elements, 3 ) of floats defining the field.
	"""
	f = open(filename,'w')
	
	# header
	f.write("# vtk DataFile Version 3.0\nvtk output\nASCII\nDATASET UNSTRUCTURED_GRID\n")
	
	# print coordinates of points
	num_verts = mesh.num_vertices
	f.write( f"POINTS {num_verts} float\n" )
	for p in mesh.vertices:
		f.write( f"{p[0]} {p[1]} {p[2]}\n" )
	
	# print indices of vertices
	num_tris = mesh.num_tris
	num_tets = mesh.num_tets
	num_elements = num_tris + num_tets
	f.write( f"CELLS {num_tris+num_tets} {4*num_tris + 5*num_tets}\n" )
	for i in range(num_tris):
		f.write( f"3 {mesh.tris[i,0]} {mesh.tris[i,1]} {mesh.tris[i,2]}\n" )
	for i in range(num_tets):
		f.write( f"4 {mesh.tets[i,0]} {mesh.tets[i,1]} {mesh.tets[i,2]} {mesh.tets[i,3]}\n" )
	
	# cell types
	f.write( f"CELL_TYPES {num_elements}\n" )
	for _ in range(num_tris):
		f.write("5\n")
	for _ in range(num_tets):
		f.write("10\n")
	
	# actual values
	if len(vertex_scalars) > 0 or len(vertex_vectors) > 0 :
		f.write( f"POINT_DATA {num_verts}\n" )
	
		for name in vertex_scalars:
			f.write( f"SCALARS {name} float\nLOOKUP_TABLE default\n" )
			for v in vertex_scalars[name]:
				f.write( f"{v}\n" )
		
		for name in vertex_vectors:
			f.write( f"VECTORS {name} float\n" )
			for v in vertex_vectors[name]:
				f.write( f"{v[0]} {v[1]} {v[2]}\n" )
	
	if len(element_scalars) > 0 or len(element_vectors) > 0 :
		f.write( f"CELL_DATA {num_elements}\n" )
	
		for name in element_scalars:
			f.write( f"SCALARS {name} float\nLOOKUP_TABLE default\n")
			for v in element_scalars[name]:
				f.write( f"{v}\n" )
		
		for name in element_vectors:
			f.write( f"VECTORS {name} float\n" )
			for v in vertex_vectors[name]:
				f.write( f"{v[0]} {v[1]} {v[2]}\n" )

	f.close()


import xml.etree.ElementTree as ET
from sys import byteorder as endianness
from base64 import b64encode

def add_data_array( parent, name, data_array, binary=True ):
	"""Helper function for write_vtk.
	"""
	darray = ET.SubElement( parent, "DataArray" )
	
	darray.set( "Name", name )
	
	if len(data_array.shape) > 1:
		darray.set( "NumberOfComponents", str(data_array.shape[-1]) )
	
	tp = str(data_array.dtype)
	if tp[0] == 'u' :
		tp = tp[:2].upper() + tp[2:]
	else:
		tp = tp[:1].upper() + tp[1:]
	darray.set( "type", tp )
	
	if binary :
		darray.set( "format", "binary" )
		num_bytes = data_array.itemsize*len(data_array.reshape(-1))
		darray.text = str(b64encode( num_bytes.to_bytes( 8, endianness ) ))[2:-1] + str(b64encode( data_array.reshape(-1).tobytes() ))[2:-1]
	else:
		darray.set( "format", "ascii" )
		darray.text = " ".join([ str(i) for i in data_array.reshape(-1) ])


def write_vtk( filename, mesh, vertex_values={}, element_values={} ):
	"""Writes a mesh (vertices, triangles) and fields defined on that mesh to VTK XML format for e.g. visualization in Paraview.
	
	Arguments
		filename : string
			Name of the VTK file to which to write the mesh. Must include the extension.
		mesh : Mesh object
			Vertices, elements, labels, and group names.
		vertex_values : dictionary of field name : array of field data
			Fields defined at the mesh vertices. The keys of the dictionary are the names of the fields.
			The values are arrays field data. Scalar fields are indicated by arrays of length num_vertices of floats,
			vector fields are indicated by ndarrays of shape ( num_vertices, 3 ) of floats.
		element_values : dictionary of field name : array of field data
			Fields defined on the mesh elements. The keys of the dictionary are the names of the fields.
			The values are arrays field data. Scalar fields are indicated by arrays of length num_elements of floats,
			vector fields are indicated by ndarrays of shape ( num_elements, 3 ) of floats.
	"""
	num_verts = mesh.num_vertices
	num_tris = mesh.num_tris
	num_tets = mesh.num_tets
	num_elements = num_tris + num_tets
	
	root = ET.Element( "VTKFile" )
	root.set( "type", "UnstructuredGrid" )
	root.set( "version", "1.0" )
	root.set( "byte_order", { "little" : "LittleEndian", "big" : "BigEndian" }[endianness] )
	root.set( "header_type", "UInt64" )

	ugrid = ET.SubElement( root, "UnstructuredGrid" )
	
	piece0 = ET.SubElement( ugrid, "Piece" )
	piece0.set( "NumberOfPoints", str(num_verts) )
	piece0.set( "NumberOfCells", str(num_elements) )
	
	# Mesh
	pts = ET.SubElement( piece0, "Points" )
	add_data_array( pts, "Points", mesh.vertices )
	cls = ET.SubElement( piece0, "Cells" )
	
	all_cells = np.zeros( 3*num_tris + 4*num_tets, dtype=np.int64 )
	if mesh.tris is not None:
		all_cells[:3*num_tris] = mesh.tris.reshape(-1)
	if mesh.tets is not None:
		all_cells[3*num_tris:] = mesh.tets.reshape(-1)
	
	cell_offsets = np.zeros( num_tris + num_tets, dtype=np.int64 )
	cell_offsets[:num_tris] = 3
	cell_offsets[num_tris:] = 4
	cell_offsets = np.cumsum( cell_offsets, out=cell_offsets )
	
	cell_types = np.ones(num_elements, dtype=np.uint8)
	cell_offsets[:num_tris] = 5
	cell_offsets[num_tris:] = 10
	
	add_data_array( cls, "connectivity", all_cells ) # vertices indices
	add_data_array( cls, "offsets", cell_offsets ) # ends of cells in previous array
	add_data_array( cls, "types", cell_types ) # cell types
	
	# Values
	if len(vertex_values) > 0 :
		pt_data = ET.SubElement( piece0, "PointData" )
		for name in vertex_values:
			add_data_array( pt_data, name, vertex_values[name] )
		
	if len(element_values) > 0 :
		pt_data = ET.SubElement( piece0, "CellData" )
		for name in element_values:			
			add_data_array( pt_data, name, element_values[name] )

	# Write to file
	from xml.dom.minidom import parseString
	xmlstr = parseString( ET.tostring(root, xml_declaration=True) )
	with open(filename, "w") as f:
		f.write( xmlstr.toprettyxml(indent="\t") )
	# TODO when have Python >= 3.9 do this
#	tree = ET.ElementTree( element=root )
#	ET.indent( tree, space='\t' )
#	tree.write( filename, xml_declaration=True )




""" PAT Files
Vertex indices are 1-indexed in the file
"""

def load_pat( meshfilename ):
	"""Loads a mesh (vertices, triangles, mesh groups, and group names) from a PATRAN file.
	
	Arguments
		meshfilename : string
			Name of the PATRAN file from which to load the mesh.
	
	Returns
		mesh : Mesh object
			Vertices, elements, labels, and group names.
	"""
	f=open(meshfilename,'r')
	for _ in range(4):
		f.readline()
	nextline = f.readline()

	vertices=[]
	while nextline[:2] == ' 1' :
		vertices.append([float(i) for i in f.readline().split()])
		f.readline()
		nextline = f.readline()

	vertices = np.vstack(vertices)

	# XXX These indices are 1-based XXX
	tris=[]
	while nextline[:2] == ' 2' :
		f.readline()
		tris.append([int(i) for i in f.readline().split()])
		nextline = f.readline()

	tris = np.vstack(tris)-1

	# XXX so are these XXX
	groupnames=[]
	groups=[]
	while nextline[:2] == '21' :
		n_vals = int(nextline.split()[2])
		tally=0
		groupnames.append(f.readline()[:-1])
		groups.append([])
		while tally < n_vals :
			groups[-1].extend([ int(v)-1 for i,v in enumerate(f.readline().split()) if i % 2 == 1 ])
			tally += 10
		nextline = f.readline()

	f.close()
	
	return Mesh( vertices, tris=tris, tri_labels=groups, groupnames=groupnames )



"""GEO mesh files
"""

def load_geo( filename ):
	"""Loads a mesh (vertices, triangles, and mesh groups) from a .geo file.
	
	Arguments
		meshfilename : string
			Name of the .geo file from which to load the mesh.
	
	Returns
		mesh : Mesh object
			Vertices, elements, labels, and group names.
	"""
	f=open(filename,"r")

	sline=f.readline().split()
	vertices=[]
	while "'Node'" in sline:
		vertices.append([float(i) for i in sline[-3:]])
		sline=f.readline().split()
	vertices=np.array(vertices)

	tris=[]
	groups=[[]]
	i=0
	currGroup=0
	while "'Triangle'" in sline:
		tris.append([int(i)-1 for i in sline[-4:-1]])
		group_i = int(sline[-1])-1
		if group_i != currGroup:
			groups.append([])
			currGroup = group_i # += 1
		groups[-1].append(i)
		i+=1
		sline=f.readline().split()
	tris=np.array(tris)

	return Mesh( vertices, tris=tris, tri_labels=groups )


def write_geo(filename, mesh ):
	"""Writes a mesh (vertices, triangles, and groups) to the .geo format.
	
	Arguments
		filename : string
			Name of the file to which to write the mesh. Must include the extension.
		mesh : Mesh object
			Vertices, elements, labels, and group names.
	"""
	f=open(filename,'w')

	for i,vert in enumerate(mesh.vertices):
		f.write( f"'Node' {i+1:>21d}   {vert[0]:15f}   {vert[1]:15f}   {vert[2]:15f}\n" )
	
	for i, tri in enumerate(mesh.tris):
		f.write( f"'Triangle' {i:>18d} 3 {tri[0]:10d} {tri[1]:10d} {tri[2]:10d} {mesh.tri_labels[i]:10d}\n" )
	
	f.close()



""" OBJ Files
Vertex indices are 1-indexed in the file
"""

def load_obj( meshfilename ):
	"""Loads a mesh (vertices, triangles, mesh groups, and group names) from an OBJ file.
	
	Arguments
		meshfilename : string
			Name of the OBJ file from which to load the mesh.
	
	Returns
		mesh : Mesh object
			Vertices, elements, labels, and group names.
	"""
	f = open(meshfilename,"r")
	line = f.readline()
	while line[0] != 'v' :
		line = f.readline()

	vertices=[]
	while line[:2] == 'v ' :
		vertices.append([float(i) for i in line.split()[1:]])
		line = f.readline()
	
	# XXX normals indicated by line[:2] == 'vn'

	tris=[]
	groupnames=[]
	groups=[]
	ind=0
	while len(line) > 2:
		if line[0] == 'g' :
			groupnames.append(line[2:-1])
			groups.append([])
		elif line[0] == 'f' :
			tris.append([ int(i) for i in re.findall( r"([0-9]+)(?://[0-9]+)?", line ) ])
			
			if len(groups) == 0:
				groupnames.append("default")
				groups.append([])
			
			groups[-1].append(ind)
			ind += 1
		line = f.readline()

	f.close()

	vertices = np.vstack(vertices)
	tris = np.vstack(tris)-1
	
	return Mesh( vertices, tris=tris, tri_labels=groups, groupnames=groupnames )


def write_obj( filename, mesh ):
	"""Writes a mesh (vertices, triangles, groups, and groupnames) to the OBJ format.
	
	Arguments
		filename : string
			Name of the file to which to write the mesh. Must include the extension.
		mesh : Mesh object
			Vertices, elements, labels, and group names.
	"""
	f=open(filename,'w')

	for vert in mesh.vertices:
		f.write( f"v {vert[0]} {vert[1]} {vert[2]}\n" )

	for i,gname in enumerate(mesh.groupnames):
		f.write( f"g {gname}\n" )
		tri_inds = np.where(mesh.tri_labels==i)[0]
		for tri_i in tri_inds:
			tri = mesh.tris[tri_i]
			f.write( f"f {tri[0]+1} {tri[1]+1} {tri[2]+1}\n" )

	f.close()


from pathlib import Path

def load_by_extension( meshfilename ):
	ext = Path(meshfilename).suffix[1:]
	
	if ext == "vtk":
		return load_legacy_vtk( meshfilename )
	
	elif ext == "pat":
		return load_pat( meshfilename )
		
	elif ext == "geo":
		return load_geo( meshfilename )
		
	elif ext == "obj":
		return load_obj( meshfilename )
		
	elif ext == "STARS":
		return load_stars( meshfilename )
	
	else:
		raise ValueError(f"Unknown mesh file extension '.{ext}'")


""" Geometry Calculations
"""

def tri_basis_areas( vertices, tris ):
	"""Computes an orthonormal vector basis for each triangle including the outward normal.
	Also returns the area of each tri since it is a byproduct of the basis calculation.
	
	Arguments
		vertices : ndarray of floats with shape ( num_vertices, 3 )
			The xyz coordinates in space of the nodes in the mesh
		tris : ndarray of integers with shape ( num_tris, 3 )
			The indices of mesh vertices defining each triangle in the mesh.
	
	Returns
		normals : ndarray of shape ( num_tris, 3 )
			The outward, unit normal of each triangle in the mesh.
		v1 : ndarray of shape ( num_tris, 3 )
			First unit basis vector in the plane of the triangle.
			Points from the first vertex to the second.
		v2 : ndarray of shape ( num_tris, 3 )
			Second unit basis vector in the plane of the triangle.
			Is orthogonal to v1, but otherwise points towards the third vertex from the first.
		areas : numpy array of length num_tris of floats
			The area of each triangle in the mesh, in mesh units.
	"""
	# Achieves outward normal
	v1 = vertices[tris[:,1],:] - vertices[tris[:,0],:]
	v2 = vertices[tris[:,2],:] - vertices[tris[:,0],:]
	normals = np.cross( v1,v2 )
	areas = np.linalg.norm(normals,axis=1) / 2.0
	
	# normalize
	normals = ( normals.T / (2*areas) ).T
	v1 = ( v1.T / np.linalg.norm(v1,axis=1) ).T
	# and orthogonalize
	v2 = v2.T - np.vecdot( v1, v2 ) * v1.T
	v2 = ( v2 / np.linalg.norm(v2,axis=0) ).T

	return normals, v1, v2, areas


def get_centroids( vertices, elements ):
	"""Computes the centroid (average of all vertices) of each element.
	
	Arguments
		vertices : ndarray of floats with shape ( num_vertices, 3 )
			The xyz coordinates in space of the nodes in the mesh
		elements : ndarray of integers with shape ( num_elements, verts_per_element )
			The indices of mesh vertices defining each element in the mesh.
	
	Returns
		centroids : ndarray of shape ( num_elements, 3 )
			The centroid of each element, computed as the mean of all vertices of the element.
	"""
	verts_per_element = elements.shape[1]
	centroids = vertices[elements[:,0]]
	for i in range(1,verts_per_element):
		centroids += vertices[elements[:,i]]
	return centroids / verts_per_element


""" Connectivity
"""
def get_nbr_map( tris ):
	"""Produces a map from each triangle to its neighboring tris.
	
	Arguments
		tris : ndarray of integers with shape ( num_tris, 3 )
			The indices of mesh vertices defining each triangle in the mesh.
	
	Returns
		nbr_map : list of lists
			nbr_map[i] is a list of indices of triangles that share vertices with tri i.
	"""
	# get tris attached to each vertex
	n_vertices = np.max(tris)+1
	vertex_members = [[] for _ in range(n_vertices)]
	for i,f in enumerate(tris):
		for v in f:
			vertex_members[v].append(i)
	
	# construct neighbors list
	nbr_map = [[] for _ in range(len(tris))]
	for i,f in enumerate(tris):
		for v in f:
			nbr_map[i].extend([n for n in vertex_members[v] if n != i])
		nbr_map[i] = np.unique(nbr_map[i])
	
	return nbr_map


def get_edges( tris ):
	"""Produces a map from edge to the indices of triangle to which it belongs.
	
	Arguments
		tris : ndarray of integers with shape ( num_tris, 3 )
			The indices of mesh vertices defining each triangle in the mesh.
	
	Returns
		edges : dictionary with edges as keys and list of triangle indices as values.
			Maps from edges to triangles including the edge. The edge is specified as a tuple of
			vertex indices defining the edge sorted least to greatest. The value is a list
			of triangle indices. E.G. { (min_vertex_ind,max_vertex_index) : [tri1 <, tri2>] }
	"""
	edges = {}
	for i,f in enumerate(tris):
		i0 = 0
		i1 = 1
		for _ in range(3):
			key = ( min( f[i0], f[i1] ), max( f[i0], f[i1] ) )
			
			edge = edges.get( key, None )
			if edge is None:
				edges[key] = [i]
			else:
				edge.append( i )
			
			i0 += 1
			i1 += 1
			i1 %= 3

	return edges


def get_edge_nbr_map( n_faces, edges ):
	"""Produces a map from each face to faces with which it shares and edge.
	
	Arguments
		n_faces : integer
			The number of faces in the mesh.
		edges : output of get_edges
			Map from edge to faces including it.
	
	Returns
		nbr_map : list of lists
			nbr_map[i] is a list of indices of faces that share edges with face i.
	"""
	nbr_map = [[] for _ in range(n_faces)]
	
	for e in edges:
		if len(edges[e]) > 1:
			i = edges[e][0]
			j = edges[e][1]
			
			nbr_map[i].append( j )
			nbr_map[j].append( i )
	
	for i in nbr_map:
		i.sort()
	
	return nbr_map





""" Finding MOM regions
"""

def get_mom_faces( nbr_map, normals, tol=0.5 ):
	"""Find faces in the mesh in regions of high curvature.
	
	Arguments
		nbr_map : list of lists
			nbr_map[i] is a list of indices of faces adjacent to face i.
		normals : ndarray of shape ( num_faces, 3 )
			The outward, unit normal of each face in the mesh.
		tol (optional) : float
			Threshold for indentifying a face as being in a region of high curvature.
			If normals[i].dot( normals[j] ) < tol for any j in nbr_map[i], then is_mom[i] is true.
	
	Returns
		is_mom : numpy array of bool
			If is_mom[i] is true, then face i is in a region of high curvature.
	"""
	n_faces = len(nbr_map)
	is_mom = np.zeros( n_faces, dtype=np.bool_ )
	
	# find where neighboring faces are not very coplanar
	for i,nbrs in enumerate(nbr_map):
		is_mom[i] = np.min(normals[nbrs,:].dot(normals[i])) < tol
	
	return is_mom


def get_mom_regions( nbr_map, normals, tol=0.5, breadth=3 ):
	"""Find connected regions in the mesh with high curvature.
	
	Arguments
		nbr_map : list of lists
			nbr_map[i] is a list of indices of faces adjacent to face i.
		normals : ndarray of shape ( num_faces, 3 )
			The outward, unit normal of each face in the mesh.
		tol (optional) : float
			Threshold for indentifying a face as being in a region of high curvature.
			If normals[i].dot( normals[j] ) < tol for any j in nbr_map[i], then curvature is considered high.
		breadth (optional) : integer
			The number of degrees of separation around a face of high curvature to include in the region.
			If breadth = 2, then the neighbors and neighbors of neighbors of each face of high curvature is
			included in the region.
	
	Returns
		mom_group_inds : numpy array of ints
			The index of the high curvature region to which each face belongs. A value of -1 indicates
			the face is not in a region of high curvature.
	"""
	is_mom = get_mom_faces( nbr_map, normals, tol )
	
	# expand mom regions
	face_stack = np.where(is_mom)[0].tolist()
	for _ in range(breadth):
		new_stack=[]
		for i in face_stack:
			for nbr in nbr_map[i]:
				if not is_mom[nbr]:
					is_mom[nbr] = True
					new_stack.append(nbr)
		face_stack = new_stack
	
	# find all connected mom regions
	mom_group_inds = -np.ones( n_faces, dtype=np.int32 )
	group_id = 0
	for i in range(n_faces):
		if is_mom[i] and mom_group_inds[i] == -1:
			nbr_stack=[i]
			while len(nbr_stack) > 0 :
				ind = nbr_stack.pop()
				if is_mom[ind] and mom_group_inds[ind] == -1:
					mom_group_inds[ind] = group_id
					nbr_stack.extend(nbr_map[ind])
			
			group_id += 1
	
	return mom_group_inds



""" Symmetry
"""

def remove_unused( mesh ):
	"""Removes any unused vertices.
	
	Arguments
		mesh : Mesh object
			Vertices, elements, labels, and group names.
	
	Returns
		new_mesh : Mesh object
			Only unique vertices, adjusted elements, and original labels and group names.
	"""
	num_tris = mesh.num_tris
	num_tets = mesh.num_tets
	
	all_inds = np.zeros( 3*num_tris + 4*num_tets, dtype=np.int64 )
	if mesh.tris is not None:
		all_cells[:3*num_tris] = mesh.tris.reshape(-1)
	if mesh.tets is not None:
		all_cells[3*num_tris:] = mesh.tets.reshape(-1)
	
	unique_inds = np.unique(all_inds)
	index_map = { old_i : new_i for new_i,old_i in enumerate(unique_inds) }
	
	new_vertices = vertices[unique_inds]
	
	list_shape = index_list.shape
	new_tris = mesh.tris.copy().reshape(-1)
	for i in range(len(new_tris)):
		new_tris[i] = index_map[ new_tris[i] ]
	new_tris = new_tris.reshape(list_shape)
	
	list_shape = index_list.shape
	new_tets = mesh.tets.copy().reshape(-1)
	for i in range(len(new_tets)):
		new_tets[i] = index_map[ new_tets[i] ]
	new_tets = new_tets.reshape(list_shape)
	
	return Mesh( new_vertices, tris=new_tris, tets=new_tets,
	             tri_labels=mesh.tri_labels, tet_labels=mesh.tet_labels,
	             groupnames=mesh.groupnames )
	


def mirror( plane, mesh, tol=1e-12 ):
	"""Mirrors a mesh about a specified plane.
	
	Arguments
		plane : "YZ", "XZ", or "XY"
			The plane about which to mirror the mesh.
		mesh : Mesh object
			Vertices, elements, labels, and group names.
		tol (optional, default=1e-12) : float
			A point this close to another is considered a duplicate and is removed.
	
	Returns
		new_mesh : Mesh object
			Augmented vertices with unused ones removed, modified elements and labels, and group names.
	"""
	num_verts = mesh.num_vertices
	
	# create mirrored points
	vertices2 = mesh.vertices.copy()
	if plane == "YZ":
		vertices2[:,0] *= -1
	elif plane == "XZ":
		vertices2[:,1] *= -1
	elif plane == "XY":
		vertices2[:,2] *= -1
	else:
		print(f"Invalid plane: {plane}")
		return None
	
	# find duplicate points
	from sklearn.neighbors import KDTree
	kdt = KDTree(mesh.vertices)
	dists,inds = kdt.query( vertices2 )
	comap = { i+num_verts : inds[i] for i in np.where(dists<=tol)[0] }
	
	new_vertices = np.vstack(( vertices,vertices2 ))
	
	# create mirrored tris
	if mesh.tris is not None:
		tris2 = tris.copy()+num_verts
		
		# re-orient normals
		tmp = tris2[:,0].copy()
		tris2[:,0] = tris2[:,1]
		tris2[:,1] = tmp[:]

		# reassign where duplicate points are used
		og_shape = tris2.shape
		tris2=tris2.reshape(-1)
		for i in range(len(tris2)):
			tris2[i] = comap.get( tris2[i], tris2[i] )
		tris2=tris2.reshape(og_shape)
		
		new_tris = np.vstack(( mesh.tris,tris2 ))
		new_tri_labels = np.concatenate(( mesh.tri_labels, mesh.tri_labels ))
	
	# create mirrored tets
	if mesh.tets is not None:
		tets2 = tets.copy()+num_verts

		# reassign where duplicate points are used
		og_shape = tets2.shape
		tets2=tets2.reshape(-1)
		for i in range(len(tets2)):
			tets2[i] = comap.get( tets2[i], tets2[i] )
		tets2=tets2.reshape(og_shape)
		
		new_tets = np.vstack(( mesh.tets,tets2 ))
		new_tet_labels = np.concatenate(( mesh.tet_labels, mesh.tet_labels ))

	new_mesh = Mesh( new_vertices,
	                 tris=new_tris, tri_labels=new_tri_labels,
	                 tets=new_tets, tet_labels=new_tet_labels,
	                 groupnames=mesh.groupnames )
	new_mesh = remove_unused( new_mesh )
	
	return new_mesh

