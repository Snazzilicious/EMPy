
# Testing full use cases for OOC hMath.
# Tests matrices need to be sufficiently large to distribute several blocks on each MPI process,
# But small enough that we can still compare to dense operations in a reasonable amount of time.
# Would like to ensure non-trivial compression is achieved




# Need a filler object for A
# B can be dense for now

# Get cluster tree for A

# Partition an hMatrix

# Create OOChMatrix from partitioned hMatrix

# Fill OOChMatrix
# ensure matches dense matrix

# Fill B

# Create pivot vector

# Do A @ B
# ensure matches dense operation

# Do A\B
# ensure matches dense operation

# Repeat solve on the right side

# Repeat for each kind of data store

# Repeat for 1, 2, 4 MPI ranks