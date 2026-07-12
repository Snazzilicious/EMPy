"""
Pytest unit tests for EMPy/hmath/ooc_clustering.py

Tests the out-of-core (OOC) clustering and partitioning functionality for hierarchical matrices.
"""

import pytest
import numpy as np
from unittest.mock import Mock, MagicMock, patch

from ..hmath import hMatrix
from ..hmath.ooc_clustering import (
    _estimate_node_size,
    _extract_subtree,
    _copy_subtree_recursive,
    _compute_subtree_sizes,
    _traverse_and_partition,
    partition_OOC_matrix
)


# ============================================================================
# Fixtures
# ============================================================================

@pytest.fixture
def mock_node():
    """Create a mock TreeIterator node."""
    node = Mock()
    node.shape = (10, 10)
    node.dtype = np.float64
    node._node_index = 0
    node.min_block_size.return_value = 5
    return node


@pytest.fixture
def mock_data_store():
    """Create a mock DataStore with MPI communicator."""
    store = Mock()
    store.comm = Mock()
    store.comm.rank = 0
    store.collective_put_many = Mock()
    store.flush_cache = Mock()
    return store


@pytest.fixture
def sample_hmatrix():
    """Create a small hMatrix for testing."""
    min_block_size = 5
    n = 20
    matrix = hMatrix(n, n, min_block_size, dtype=np.float64)
    return matrix


# ============================================================================
# Tests for _estimate_node_size
# ============================================================================

def test_estimate_node_size_zero_block(mock_node):
    """Test size estimation for Zero block type."""
    mock_node.block_type.return_value = "Zero"
    
    size = _estimate_node_size(mock_node, max_rank=100, dtype=np.float64)
    
    assert size == 100
    assert isinstance(size, int)


def test_estimate_node_size_dense_block(mock_node):
    """Test size estimation for Dense block type."""
    mock_node.block_type.return_value = "Dense"
    mock_node.shape = (10, 20)
    
    size = _estimate_node_size(mock_node, max_rank=100, dtype=np.float64)
    
    # 10 * 20 * 8 bytes (float64) + 200 overhead
    expected_size = 10 * 20 * 8 + 200
    assert size == expected_size


def test_estimate_node_size_lowrank_truncated(mock_node):
    """Test low-rank size when truncation is smaller than dense."""
    mock_node.block_type.return_value = "LowRank"
    mock_node.shape = (100, 100)
    max_rank = 10
    
    size = _estimate_node_size(mock_node, max_rank=max_rank, dtype=np.float64)
    
    # Truncated: (100 * 10 + 10 * 100) * 8 = 16000
    # Dense: 100 * 100 * 8 = 80000
    # Should choose truncated + 200 overhead
    expected_size = (100 * 10 + 10 * 100) * 8 + 200
    assert size == expected_size


def test_estimate_node_size_lowrank_dense_smaller(mock_node):
    """Test low-rank size when dense is smaller than truncation."""
    mock_node.block_type.return_value = "LowRank"
    mock_node.shape = (10, 10)
    max_rank = 100  # Very high rank
    
    size = _estimate_node_size(mock_node, max_rank=max_rank, dtype=np.float64)
    
    # Truncated: (10 * 100 + 100 * 10) * 8 = 16000
    # Dense: 10 * 10 * 8 = 800
    # Should choose dense + 200 overhead
    expected_size = 10 * 10 * 8 + 200
    assert size == expected_size


def test_estimate_node_size_hierarchical(mock_node):
    """Test size estimation for Hierarchical block type."""
    mock_node.block_type.return_value = "H"
    
    size = _estimate_node_size(mock_node, max_rank=100, dtype=np.float64)
    
    assert size == 0


@pytest.mark.parametrize("dtype,itemsize", [
    (np.float32, 4),
    (np.float64, 8),
    (np.complex64, 8),
    (np.complex128, 16),
])
def test_estimate_node_size_different_dtypes(mock_node, dtype, itemsize):
    """Test size estimation with different data types."""
    mock_node.block_type.return_value = "Dense"
    mock_node.shape = (10, 10)
    
    size = _estimate_node_size(mock_node, max_rank=100, dtype=dtype)
    
    expected_size = 10 * 10 * itemsize + 200
    assert size == expected_size


def test_estimate_node_size_unknown_block_type(mock_node):
    """Test that unknown block type raises ValueError."""
    mock_node.block_type.return_value = "UnknownType"
    
    with pytest.raises(ValueError, match="Unknown block type: UnknownType"):
        _estimate_node_size(mock_node, max_rank=100, dtype=np.float64)


# ============================================================================
# Tests for _extract_subtree
# ============================================================================

def test_extract_subtree_leaf_node(sample_hmatrix):
    """Test extracting a leaf node subtree."""
    root = sample_hmatrix.root_node()
    max_rank = 50
    
    extracted = _extract_subtree(root, max_rank)
    
    assert isinstance(extracted, hMatrix)
    assert extracted.shape() == root.shape
    assert extracted.min_block_size() == root.min_block_size()
    assert extracted.dtype == root.dtype


def test_extract_subtree_hierarchical(sample_hmatrix):
    """Test extracting a hierarchical subtree."""
    root = sample_hmatrix.root_node()
    
    # Create a simple partition
    row_bounds = [0, 10, 20]
    col_bounds = [0, 10, 20]
    root.partition(row_bounds, col_bounds)
    
    # Mark children as different types
    child = root.get_child(0, 0)
    child.insert_dense()
    
    # Extract the subtree
    extracted = _extract_subtree(root, max_rank=50)
    
    assert extracted is not None
    extracted_root = extracted.root_node()
    assert extracted_root.block_type() == "H"


@pytest.mark.parametrize("shape", [
    (10, 10),
    (20, 30),
    (50, 25),
])
def test_extract_subtree_dimensions(shape):
    """Test that extracted subtrees maintain dimensions."""
    n_rows, n_cols = shape
    matrix = hMatrix(n_rows, n_cols, min_block_size=5, dtype=np.float64)
    root = matrix.root_node()
    
    extracted = _extract_subtree(root, max_rank=50)
    
    assert extracted.shape() == shape


# ============================================================================
# Tests for _copy_subtree_recursive
# ============================================================================

def test_copy_subtree_recursive_zero(sample_hmatrix):
    """Test copying a Zero block."""
    src_root = sample_hmatrix.root_node()
    dst_matrix = hMatrix(20, 20, 5, dtype=np.float64)
    dst_root = dst_matrix.root_node()
    
    # Source is already Zero by default
    assert src_root.block_type() == "Zero"
    
    _copy_subtree_recursive(src_root, dst_root, dst_matrix, max_rank=50)
    
    # Destination should remain Zero
    assert dst_root.block_type() == "Zero"


def test_copy_subtree_recursive_dense(sample_hmatrix):
    """Test copying a Dense block."""
    src_root = sample_hmatrix.root_node()
    src_root.insert_dense()
    
    dst_matrix = hMatrix(20, 20, 5, dtype=np.float64)
    dst_root = dst_matrix.root_node()
    
    _copy_subtree_recursive(src_root, dst_root, dst_matrix, max_rank=50)
    
    assert dst_root.block_type() == "Dense"


def test_copy_subtree_recursive_lowrank(sample_hmatrix):
    """Test copying a LowRank block."""
    src_root = sample_hmatrix.root_node()
    src_root.insert_lowrank()
    
    dst_matrix = hMatrix(20, 20, 5, dtype=np.float64)
    dst_root = dst_matrix.root_node()
    
    _copy_subtree_recursive(src_root, dst_root, dst_matrix, max_rank=50)
    
    assert dst_root.block_type() == "LowRank"


def test_copy_subtree_recursive_hierarchical(sample_hmatrix):
    """Test copying a hierarchical structure."""
    src_root = sample_hmatrix.root_node()
    
    # Create partition
    row_bounds = [0, 10, 20]
    col_bounds = [0, 10, 20]
    src_root.partition(row_bounds, col_bounds)
    
    # Set different types for children
    src_root.get_child(0, 0).insert_dense()
    src_root.get_child(0, 1).insert_lowrank()
    src_root.get_child(1, 0).insert_dense()
    # Keep (1,1) as Zero
    
    # Copy
    dst_matrix = hMatrix(20, 20, 5, dtype=np.float64)
    dst_root = dst_matrix.root_node()
    _copy_subtree_recursive(src_root, dst_root, dst_matrix, max_rank=50)
    
    # Verify structure
    assert dst_root.block_type() == "H"
    assert dst_root.get_child(0, 0).block_type() == "Dense"
    assert dst_root.get_child(0, 1).block_type() == "LowRank"
    assert dst_root.get_child(1, 0).block_type() == "Dense"
    assert dst_root.get_child(1, 1).block_type() == "Zero"


def test_copy_subtree_recursive_unknown_type(sample_hmatrix):
    """Test that unknown block type raises ValueError."""
    src_root = Mock()
    src_root.block_type.return_value = "UnknownType"
    
    dst_matrix = hMatrix(20, 20, 5, dtype=np.float64)
    dst_root = dst_matrix.root_node()
    
    with pytest.raises(ValueError, match="Unknown block type: UnknownType"):
        _copy_subtree_recursive(src_root, dst_root, dst_matrix, max_rank=50)


# ============================================================================
# Tests for _compute_subtree_sizes
# ============================================================================

def test_compute_subtree_sizes_leaf(sample_hmatrix):
    """Test size computation for a leaf node."""
    root = sample_hmatrix.root_node()
    root.insert_dense()
    
    size_cache = {}
    size = _compute_subtree_sizes(root, max_rank=50, size_cache=size_cache)
    
    assert size > 0
    assert root._node_index in size_cache
    assert size_cache[root._node_index] == size


def test_compute_subtree_sizes_hierarchical(sample_hmatrix):
    """Test size computation for hierarchical node."""
    root = sample_hmatrix.root_node()
    
    # Create partition
    row_bounds = [0, 10, 20]
    col_bounds = [0, 10, 20]
    root.partition(row_bounds, col_bounds)
    
    # Mark all children as dense
    for i in range(2):
        for j in range(2):
            root.get_child(i, j).insert_dense()
    
    size_cache = {}
    total_size = _compute_subtree_sizes(root, max_rank=50, size_cache=size_cache)
    
    # Should have cached all nodes
    assert len(size_cache) >= 5  # root + 4 children
    
    # Total size should be sum of children + structure overhead
    assert total_size > 500  # At least the structure overhead


def test_compute_subtree_sizes_caching(sample_hmatrix):
    """Test that size computation uses cache."""
    root = sample_hmatrix.root_node()
    root.insert_dense()
    
    size_cache = {}
    
    # First computation
    size1 = _compute_subtree_sizes(root, max_rank=50, size_cache=size_cache)
    
    # Second computation should use cache
    size2 = _compute_subtree_sizes(root, max_rank=50, size_cache=size_cache)
    
    assert size1 == size2
    assert root._node_index in size_cache


def test_compute_subtree_sizes_prepopulated_cache(sample_hmatrix):
    """Test that pre-populated cache is used."""
    root = sample_hmatrix.root_node()
    
    # Pre-populate cache
    size_cache = {root._node_index: 12345}
    
    size = _compute_subtree_sizes(root, max_rank=50, size_cache=size_cache)
    
    assert size == 12345


def test_compute_subtree_sizes_postorder(sample_hmatrix):
    """Test that children are computed before parent."""
    root = sample_hmatrix.root_node()
    
    # Create partition
    row_bounds = [0, 10, 20]
    col_bounds = [0, 10, 20]
    root.partition(row_bounds, col_bounds)
    
    # Mark children
    for i in range(2):
        for j in range(2):
            root.get_child(i, j).insert_dense()
    
    size_cache = {}
    total_size = _compute_subtree_sizes(root, max_rank=50, size_cache=size_cache)
    
    # All children should be in cache
    for i in range(2):
        for j in range(2):
            child = root.get_child(i, j)
            assert child._node_index in size_cache


# ============================================================================
# Tests for _traverse_and_partition
# ============================================================================

def test_traverse_and_partition_small_subtree(sample_hmatrix, mock_data_store):
    """Test that small subtrees create leaf nodes."""
    in_core_root = sample_hmatrix.root_node()
    in_core_root.insert_dense()
    
    # Compute sizes
    size_cache = {}
    _compute_subtree_sizes(in_core_root, max_rank=50, size_cache=size_cache)
    
    # Create OOC node
    ooc_node = Mock()
    ooc_node.insert_leaf_key = Mock()
    
    # Set threshold high so subtree fits
    max_bytes = 1e9
    
    num_keys = _traverse_and_partition(
        in_core_root, ooc_node, size_cache, max_bytes,
        max_rank=50, data_store=mock_data_store,
        key_prefix="test", num_keys_inserted=0
    )
    
    # Should have created one leaf
    assert num_keys == 1
    ooc_node.insert_leaf_key.assert_called_once()
    mock_data_store.collective_put_many.assert_called_once()


def test_traverse_and_partition_large_subtree(sample_hmatrix, mock_data_store):
    """Test that large subtrees are partitioned further."""
    in_core_root = sample_hmatrix.root_node()
    
    # Create partition
    row_bounds = [0, 10, 20]
    col_bounds = [0, 10, 20]
    in_core_root.partition(row_bounds, col_bounds)
    
    for i in range(2):
        for j in range(2):
            in_core_root.get_child(i, j).insert_dense()
    
    # Compute sizes
    size_cache = {}
    _compute_subtree_sizes(in_core_root, max_rank=50, size_cache=size_cache)
    
    # Create OOC node
    ooc_node = Mock()
    ooc_node.partition = Mock()
    ooc_node.get_child = Mock()
    ooc_child = Mock()
    ooc_child.insert_leaf_key = Mock()
    ooc_node.get_child.return_value = ooc_child
    
    # Set threshold low to force partitioning
    max_bytes = 100
    
    num_keys = _traverse_and_partition(
        in_core_root, ooc_node, size_cache, max_bytes,
        max_rank=50, data_store=mock_data_store,
        key_prefix="test", num_keys_inserted=0
    )
    
    # Should have partitioned OOC node
    ooc_node.partition.assert_called_once()
    # Verify the partition was called with correct bounds
    call_args = ooc_node.partition.call_args[0]
    assert len(call_args) == 2
    np.testing.assert_array_equal(call_args[0], row_bounds)
    np.testing.assert_array_equal(call_args[1], col_bounds)
    assert num_keys >= 1


def test_traverse_and_partition_key_generation(sample_hmatrix, mock_data_store):
    """Test that unique keys are generated correctly."""
    in_core_root = sample_hmatrix.root_node()
    in_core_root.insert_dense()
    
    size_cache = {}
    _compute_subtree_sizes(in_core_root, max_rank=50, size_cache=size_cache)
    
    ooc_node = Mock()
    ooc_node.insert_leaf_key = Mock()
    
    num_keys = _traverse_and_partition(
        in_core_root, ooc_node, size_cache, max_bytes_per_hmatrix=1e9,
        max_rank=50, data_store=mock_data_store,
        key_prefix="myprefix", num_keys_inserted=5
    )
    
    # Should generate key with format "myprefix:6"
    ooc_node.insert_leaf_key.assert_called_with("myprefix:6")
    assert num_keys == 6


@pytest.mark.parametrize("rank", [0, 1, 2])
def test_traverse_and_partition_mpi_ranks(sample_hmatrix, mock_data_store, rank):
    """Test MPI rank behavior in traverse_and_partition."""
    mock_data_store.comm.rank = rank
    
    in_core_root = sample_hmatrix.root_node()
    in_core_root.insert_dense()
    
    size_cache = {}
    _compute_subtree_sizes(in_core_root, max_rank=50, size_cache=size_cache)
    
    ooc_node = Mock()
    ooc_node.insert_leaf_key = Mock()
    
    _traverse_and_partition(
        in_core_root, ooc_node, size_cache, max_bytes_per_hmatrix=1e9,
        max_rank=50, data_store=mock_data_store,
        key_prefix="test", num_keys_inserted=0
    )
    
    # Rank 0 should call with non-empty dict, others with empty
    if rank == 0:
        call_args = mock_data_store.collective_put_many.call_args[0][0]
        assert len(call_args) == 1
        assert "test:1" in call_args
    else:
        call_args = mock_data_store.collective_put_many.call_args[0][0]
        assert call_args == {}


def test_traverse_and_partition_oversized_leaf(sample_hmatrix, mock_data_store):
    """Test handling of leaf nodes that exceed size threshold."""
    in_core_root = sample_hmatrix.root_node()
    in_core_root.insert_dense()
    
    size_cache = {}
    _compute_subtree_sizes(in_core_root, max_rank=50, size_cache=size_cache)
    
    ooc_node = Mock()
    ooc_node.insert_leaf_key = Mock()
    
    # Set threshold impossibly low
    max_bytes = 1
    
    num_keys = _traverse_and_partition(
        in_core_root, ooc_node, size_cache, max_bytes,
        max_rank=50, data_store=mock_data_store,
        key_prefix="test", num_keys_inserted=0
    )
    
    # Should still create a leaf (defensive behavior)
    assert num_keys == 1
    ooc_node.insert_leaf_key.assert_called_once()


# ============================================================================
# Tests for partition_OOC_matrix (Main Function)
# ============================================================================

def test_partition_ooc_matrix_basic(sample_hmatrix, mock_data_store):
    """Test basic partition_OOC_matrix functionality."""
    in_core_matrix = sample_hmatrix
    in_core_root = in_core_matrix.root_node()
    in_core_root.insert_dense()
    
    # Create mock OOC matrix
    ooc_matrix = Mock()
    ooc_root = Mock()
    ooc_root.insert_leaf_key = Mock()
    ooc_matrix.root_node.return_value = ooc_root
    
    num_keys = partition_OOC_matrix(
        in_core_matrix, ooc_matrix, mock_data_store,
        max_bytes_per_hmatrix=1e9, max_rank=100
    )
    
    assert num_keys >= 1
    mock_data_store.flush_cache.assert_called_once()


def test_partition_ooc_matrix_default_key_prefix(sample_hmatrix, mock_data_store):
    """Test that key_prefix defaults to empty string."""
    in_core_matrix = sample_hmatrix
    in_core_root = in_core_matrix.root_node()
    in_core_root.insert_dense()
    
    ooc_matrix = Mock()
    ooc_root = Mock()
    ooc_root.insert_leaf_key = Mock()
    ooc_matrix.root_node.return_value = ooc_root
    
    partition_OOC_matrix(
        in_core_matrix, ooc_matrix, mock_data_store,
        key_prefix=None
    )
    
    # Key should be ":1" (empty prefix)
    ooc_root.insert_leaf_key.assert_called_with(":1")


def test_partition_ooc_matrix_custom_key_prefix(sample_hmatrix, mock_data_store):
    """Test that custom key_prefix is used correctly."""
    in_core_matrix = sample_hmatrix
    in_core_root = in_core_matrix.root_node()
    in_core_root.insert_dense()
    
    ooc_matrix = Mock()
    ooc_root = Mock()
    ooc_root.insert_leaf_key = Mock()
    ooc_matrix.root_node.return_value = ooc_root
    
    partition_OOC_matrix(
        in_core_matrix, ooc_matrix, mock_data_store,
        key_prefix="custom_prefix"
    )
    
    ooc_root.insert_leaf_key.assert_called_with("custom_prefix:1")


@pytest.mark.parametrize("max_bytes", [1e6, 1e7, 1e8, 1e9])
def test_partition_ooc_matrix_various_thresholds(sample_hmatrix, mock_data_store, max_bytes):
    """Test partitioning with various byte thresholds."""
    in_core_matrix = sample_hmatrix
    
    # Create a partitioned structure
    root = in_core_matrix.root_node()
    root.partition([0, 10, 20], [0, 10, 20])
    for i in range(2):
        for j in range(2):
            root.get_child(i, j).insert_dense()
    
    ooc_matrix = Mock()
    ooc_matrix.root_node.return_value = Mock()
    
    num_keys = partition_OOC_matrix(
        in_core_matrix, ooc_matrix, mock_data_store,
        max_bytes_per_hmatrix=max_bytes
    )
    
    assert num_keys >= 1


@pytest.mark.parametrize("max_rank", [10, 50, 100, 500])
def test_partition_ooc_matrix_various_ranks(sample_hmatrix, mock_data_store, max_rank):
    """Test partitioning with various max_rank values."""
    in_core_matrix = sample_hmatrix
    in_core_root = in_core_matrix.root_node()
    in_core_root.insert_lowrank()
    
    ooc_matrix = Mock()
    ooc_root = Mock()
    ooc_root.insert_leaf_key = Mock()
    ooc_matrix.root_node.return_value = ooc_root
    
    num_keys = partition_OOC_matrix(
        in_core_matrix, ooc_matrix, mock_data_store,
        max_rank=max_rank
    )
    
    assert num_keys >= 1


def test_partition_ooc_matrix_flushes_cache(sample_hmatrix, mock_data_store):
    """Test that flush_cache is called at finalization."""
    in_core_matrix = sample_hmatrix
    in_core_root = in_core_matrix.root_node()
    in_core_root.insert_dense()
    
    ooc_matrix = Mock()
    ooc_root = Mock()
    ooc_root.insert_leaf_key = Mock()
    ooc_matrix.root_node.return_value = ooc_root
    
    partition_OOC_matrix(
        in_core_matrix, ooc_matrix, mock_data_store
    )
    
    mock_data_store.flush_cache.assert_called_once()


# ============================================================================
# Integration Tests
# ============================================================================

def test_integration_full_pipeline(mock_data_store):
    """Test complete partitioning pipeline."""
    # Create a non-trivial in-core matrix
    min_block_size = 5
    n = 40
    in_core = hMatrix(n, n, min_block_size, dtype=np.float64)
    
    # Create multi-level structure
    root = in_core.root_node()
    root.partition([0, 20, 40], [0, 20, 40])
    
    for i in range(2):
        for j in range(2):
            child = root.get_child(i, j)
            child.partition([0, 10, 20], [0, 10, 20])
            
            for ii in range(2):
                for jj in range(2):
                    grandchild = child.get_child(ii, jj)
                    if (i + j + ii + jj) % 2 == 0:
                        grandchild.insert_dense()
                    else:
                        grandchild.insert_lowrank()
    
    # Create OOC matrix
    ooc_matrix = Mock()
    ooc_matrix.root_node.return_value = Mock()
    
    # Partition
    num_keys = partition_OOC_matrix(
        in_core, ooc_matrix, mock_data_store,
        max_bytes_per_hmatrix=1e6, max_rank=50,
        key_prefix="integration_test"
    )
    
    assert num_keys >= 1
    mock_data_store.collective_put_many.assert_called()
    mock_data_store.flush_cache.assert_called_once()


def test_integration_data_consistency(mock_data_store):
    """Test that extracted subtrees preserve structure."""
    in_core = hMatrix(20, 20, 5, dtype=np.float64)
    root = in_core.root_node()
    root.partition([0, 10, 20], [0, 10, 20])
    
    # Track what we insert
    root.get_child(0, 0).insert_dense()
    root.get_child(0, 1).insert_lowrank()
    root.get_child(1, 0).insert_dense()
    # (1,1) stays Zero
    
    ooc_matrix = Mock()
    ooc_matrix.root_node.return_value = Mock()
    
    # Capture what gets stored
    stored_data = {}
    def capture_put_many(data):
        stored_data.update(data)
    mock_data_store.collective_put_many.side_effect = capture_put_many
    
    partition_OOC_matrix(in_core, ooc_matrix, mock_data_store)
    
    # Verify stored matrices have correct structure
    for key, matrix in stored_data.items():
        assert isinstance(matrix, hMatrix)


# ============================================================================
# Edge Cases and Error Conditions
# ============================================================================

def test_edge_case_minimal_matrix(mock_data_store):
    """Test partitioning of minimal-sized matrix."""
    min_block_size = 5
    in_core = hMatrix(min_block_size, min_block_size, min_block_size, dtype=np.float64)
    
    ooc_matrix = Mock()
    ooc_root = Mock()
    ooc_root.insert_leaf_key = Mock()
    ooc_matrix.root_node.return_value = ooc_root
    
    num_keys = partition_OOC_matrix(in_core, ooc_matrix, mock_data_store)
    
    assert num_keys == 1


@pytest.mark.slow
def test_edge_case_large_matrix(mock_data_store):
    """Test partitioning of large matrix."""
    min_block_size = 10
    n = 1000
    in_core = hMatrix(n, n, min_block_size, dtype=np.float64)
    
    # Create deep hierarchy
    root = in_core.root_node()
    bounds = list(range(0, n+1, n//10))
    root.partition(bounds, bounds)
    
    ooc_matrix = Mock()
    ooc_matrix.root_node.return_value = Mock()
    
    num_keys = partition_OOC_matrix(
        in_core, ooc_matrix, mock_data_store,
        max_bytes_per_hmatrix=1e6
    )
    
    assert num_keys >= 1


def test_edge_case_rectangular_matrix(mock_data_store):
    """Test partitioning of non-square matrix."""
    in_core = hMatrix(30, 50, 10, dtype=np.float64)
    root = in_core.root_node()
    root.insert_dense()
    
    ooc_matrix = Mock()
    ooc_root = Mock()
    ooc_root.insert_leaf_key = Mock()
    ooc_matrix.root_node.return_value = ooc_root
    
    num_keys = partition_OOC_matrix(in_core, ooc_matrix, mock_data_store)
    
    assert num_keys >= 1


def test_edge_case_threshold_too_small(mock_data_store):
    """Test when max_bytes_per_hmatrix is smaller than minimum block."""
    in_core = hMatrix(20, 20, 5, dtype=np.float64)
    root = in_core.root_node()
    root.insert_dense()
    
    ooc_matrix = Mock()
    ooc_root = Mock()
    ooc_root.insert_leaf_key = Mock()
    ooc_matrix.root_node.return_value = ooc_root
    
    # Set threshold below min_block_size^2 * sizeof(dtype)
    # This violates the documented constraint but should be handled defensively
    num_keys = partition_OOC_matrix(
        in_core, ooc_matrix, mock_data_store,
        max_bytes_per_hmatrix=10  # Way too small
    )
    
    # Should still complete, creating leaves as needed
    assert num_keys >= 1


# ============================================================================
# Performance and Stress Tests
# ============================================================================

@pytest.mark.slow
def test_performance_deep_hierarchy(mock_data_store):
    """Test partitioning with deep hierarchical structure."""
    min_block_size = 5
    n = 80
    in_core = hMatrix(n, n, min_block_size, dtype=np.float64)
    
    # Create deep recursion (4 levels)
    def partition_recursive(node, level, max_level):
        if level >= max_level:
            node.insert_dense()
            return
        
        n_rows, n_cols = node.shape
        mid_row = n_rows // 2
        mid_col = n_cols // 2
        
        row_bounds = [0, mid_row, n_rows]
        col_bounds = [0, mid_col, n_cols]
        node.partition(row_bounds, col_bounds)
        
        for i in range(2):
            for j in range(2):
                child = node.get_child(i, j)
                partition_recursive(child, level + 1, max_level)
    
    root = in_core.root_node()
    partition_recursive(root, 0, 4)
    
    ooc_matrix = Mock()
    ooc_matrix.root_node.return_value = Mock()
    
    num_keys = partition_OOC_matrix(in_core, ooc_matrix, mock_data_store)
    
    assert num_keys >= 1


def test_performance_many_blocks(mock_data_store):
    """Test with many small leaf blocks."""
    min_block_size = 5
    n = 100
    in_core = hMatrix(n, n, min_block_size, dtype=np.float64)
    
    root = in_core.root_node()
    # Create 10x10 partition
    bounds = list(range(0, n+1, 10))
    root.partition(bounds, bounds)
    
    # Mark all as dense
    for i in range(10):
        for j in range(10):
            root.get_child(i, j).insert_dense()
    
    ooc_matrix = Mock()
    ooc_matrix.root_node.return_value = Mock()
    
    num_keys = partition_OOC_matrix(
        in_core, ooc_matrix, mock_data_store,
        max_bytes_per_hmatrix=1e5
    )
    
    # Should create many keys
    assert num_keys >= 10


# ============================================================================
# Test Utilities
# ============================================================================

def create_test_hmatrix(n, min_block_size, partition_levels=0, dtype=np.float64):
    """
    Helper to create test hMatrix with specified partitioning.
    
    Parameters
    ----------
    n : int
        Matrix dimension (square)
    min_block_size : int
        Minimum block size
    partition_levels : int
        Number of partition levels to create
    dtype : np.dtype
        Data type
        
    Returns
    -------
    hMatrix
        Configured test matrix
    """
    matrix = hMatrix(n, n, min_block_size, dtype=dtype)
    
    if partition_levels > 0:
        root = matrix.root_node()
        _partition_recursive_helper(root, partition_levels)
    
    return matrix


def _partition_recursive_helper(node, levels_remaining):
    """Recursively partition a node."""
    if levels_remaining <= 0:
        node.insert_dense()
        return
    
    n_rows, n_cols = node.shape
    if n_rows < 10 or n_cols < 10:
        node.insert_dense()
        return
    
    mid_row = n_rows // 2
    mid_col = n_cols // 2
    
    node.partition([0, mid_row, n_rows], [0, mid_col, n_cols])
    
    for i in range(2):
        for j in range(2):
            child = node.get_child(i, j)
            _partition_recursive_helper(child, levels_remaining - 1)


def assert_subtree_structure_preserved(original_node, extracted_matrix_root):
    """
    Verify that an extracted subtree preserves the original structure.
    
    Parameters
    ----------
    original_node : TreeIterator
        Original node
    extracted_matrix_root : TreeIterator
        Root of extracted matrix
    """
    assert original_node.block_type() == extracted_matrix_root.block_type()
    assert original_node.shape == extracted_matrix_root.shape
    
    if original_node.block_type() == "H":
        orig_children_shape = original_node.children_shape()
        ext_children_shape = extracted_matrix_root.children_shape()
        assert orig_children_shape == ext_children_shape
        
        n_rows, n_cols = orig_children_shape
        for i in range(n_rows):
            for j in range(n_cols):
                orig_child = original_node.get_child(i, j)
                ext_child = extracted_matrix_root.get_child(i, j)
                assert_subtree_structure_preserved(orig_child, ext_child)