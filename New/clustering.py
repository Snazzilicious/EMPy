


def get_cluster_tree( pts, min_block_size=256 ):

	sorted_inds = np.arange(len(pts))
	range_stack = [ ( 0, len(pts) ) ]

	while len(range_stack) > 0:
		begin,end = range_stack.pop()
		
		# Group spatially
		pca = PCA( 1 )
		dists = pca.fit_transform( pts[sorted_inds[begin:end]] )
		reorder = np.argsort( dists )
		sorted_inds[begin:end] = sorted_inds[begin:end][reorder]
		
		# make new nodes for each group
		node.children = [ InnerNode( ind_ranges[i], ind_ranges[i+1], sorted_inds, centroids ) for i in range(N_CHILDREN) ]

		# push all the children onto a stack/queue
		node_stack.extend([ child for child in node.children if child.n_members() >= MAX_MEMBERS ])

	return root, sorted_inds


from sklearn.decomposition import PCA


def get_cluster_tree( pts, max_diam_over_dist=1.0 ):

	# Sort all pts spatially,
	pca = PCA( 1 ).fit( pts )
	positions = pca.transform( pts ).reshape(-1)
	reorder = np.argsort( positions )
	positions = positions[ reorder ]
	
	# informed by Adm cond. 2*diam + dist = L, diam/dist = max_diam_over_dist
	L = positions[-1]-positions[0]
	dist = L / (2*max_diam_over_dist+1)
	diam = ( L - dist ) / 2.0
	
	
	
	# doubly recurse the tree
	# At each level, compare all pairs of groups of points for admissibility


# 2*diam + dist = L
# r = diam / dist
# dist*r = diam
# 2*r*dist + dist = L
# dist = L / ( 2*r+1 )
# diam = ( L - dist ) / 2

pos1 = positions[0] + diam/2
pca.inverse_transform( pos1 )
pca.inverse_transform( [pos1] )
centroids[ reorder[0] ]
fig = plt.figure()
ax = fig.add_subplot(projection='3d')
ax.scatter(centroids[:,0],centroids[:,1],centroids[:,2])
ax.scatter([-0.86855201],  [0.99209944], [ 0.79756457])
pos2 = positions[-1] - diam/2
pca.inverse_transform( [pos2] )
ax.scatter([1.18824236],  [0.00124341], [-0.02540666])
ax = fig.add_subplot(projection='3d')
fig = plt.figure()
ax = fig.add_subplot(projection='3d')
ax.scatter(centroids[:,0],centroids[:,1],centroids[:,2])
ax.scatter([1.18824236],  [0.00124341], [-0.02540666],s=[10])
fig = plt.figure()
ax = fig.add_subplot(projection='3d')
ax.scatter(centroids[:,0],centroids[:,1],centroids[:,2])
ax.scatter([1.18824236],  [0.00124341], [-0.02540666],s=[50])
ax.scatter([-0.86855201],  [0.99209944], [ 0.79756457],s=[100])
