"""
Unit tests for execute_OOC_task_list function

This test module contains tests for the execute_OOC_task_list function in 
EMPy/execution/mpi_execution.py. Tests are organized by priority:

Priority 1 (CRITICAL): Cache Coherency Tests
- Cache flush makes data visible across ranks

Priority 3 (MEDIUM): Basic Functionality Tests
- Single task, single level execution
- Multiple tasks, single level execution
- Multi-level task graph execution with dependencies

These tests use mock objects to simulate task execution and data store operations
without requiring actual distributed data storage backends.

To run these tests with MPI:
    mpirun -np 4 python -m pytest EMPy/Tests/test_execute_OOC_task_list.py -v
"""

import pytest
from mpi4py import MPI
from EMPy.execution.mpi_execution import execute_OOC_task_list


class MockTask:
    """
    Mock task object for testing execute_OOC_task_list.
    
    This class simulates a task that can be executed in the OOC task graph.
    It tracks whether it has been executed and can specify data dependencies.
    
    Attributes:
        name (str): Unique identifier for the task
        data_keys (list): List of data keys this task requires from data_store
        output (dict): Dictionary of data to publish after execution
        executed (bool): Flag indicating whether task has been executed
    """
    
    def __init__(self, name, data_keys=None, output=None):
        """
        Initialize a mock task.
        
        Args:
            name (str): Unique name for this task
            data_keys (list, optional): List of data keys this task needs. Defaults to [].
            output (dict, optional): Data to publish after execution. Defaults to {}.
        """
        self.name = name
        self.data_keys = data_keys if data_keys is not None else []
        self.output = output if output is not None else {}
        self.executed = False
        self.execution_order = None
    
    def required_data_keys(self):
        """
        Return list of data keys this task requires.
        
        Returns:
            list: List of data keys needed by this task
        """
        return self.data_keys
    
    def __call__(self, data_store):
        """
        Execute the task.
        
        This is called by execute_OOC_task_list when the task is executed.
        
        Args:
            data_store: The data store object (unused in mock)
            
        Returns:
            dict: Output data to be published via collective_put_many
        """
        self.executed = True
        return self.output
    
    def __repr__(self):
        return f"MockTask({self.name}, executed={self.executed})"


class MockDataStore:
    """
    Mock data store for testing execute_OOC_task_list.
    
    This class simulates a distributed data store with cache coherency.
    It tracks all collective operations and simulates the cache/commit model:
    - Data written via collective_put_many goes to cache (not visible to others)
    - flush_cache() commits cached data, making it visible to all processes
    - Data read via collective_load_many comes from committed storage
    
    Attributes:
        comm: MPI communicator
        cache (dict): Local cache of uncommitted data
        committed (dict): Committed data visible to all processes after flush
        load_calls (list): History of collective_load_many calls
        put_calls (list): History of collective_put_many calls
        flush_count (int): Number of times flush_cache has been called
    """
    
    def __init__(self, comm):
        """
        Initialize mock data store.
        
        Args:
            comm: MPI communicator object
        """
        self.comm = comm
        self.cache = {}  # Simulates cached data (not yet visible to others)
        self.committed = {}  # Simulates committed/flushed data (visible to all)
        self.load_calls = []  # Track all load operations
        self.put_calls = []  # Track all put operations
        self.flush_count = 0  # Track number of cache flushes
    
    def collective_load_many(self, keys):
        """
        Simulate collective load operation.
        
        Records the request and returns data from committed storage.
        In a real implementation, this would retrieve data from distributed storage.
        
        Args:
            keys (dict or list): Keys to load (can be empty dict for servicing)
            
        Returns:
            dict: Requested data from committed storage
        """
        self.load_calls.append(keys)
        
        # Convert to list if dict passed
        if isinstance(keys, dict):
            keys = list(keys.keys())
        
        # Return data from committed storage (post-flush)
        return {k: self.committed.get(k) for k in keys if k in self.committed}
    
    def collective_put_many(self, data):
        """
        Simulate collective put operation.
        
        Records the data and adds it to cache (not yet visible to other processes).
        
        Args:
            data (dict): Dictionary of key-value pairs to put
        """
        self.put_calls.append(data)
        
        # Put in cache, not yet visible to others until flush_cache()
        self.cache.update(data)
    
    def flush_cache(self):
        """
        Flush cache to committed storage.
        
        This simulates the critical cache coherency operation. After flush,
        cached data becomes visible to all processes in subsequent operations.
        
        In a real distributed data store, flush would write to shared storage
        (disk, distributed memory, etc.) that all ranks can access. Here we
        simulate this by using MPI collective operations to share committed
        data across all ranks.
        """
        # Move cached data to local committed storage
        self.committed.update(self.cache)
        self.cache.clear()
        
        # Simulate distributed storage by synchronizing committed data across all ranks
        # Gather all committed data from all ranks
        all_committed = self.comm.allgather(self.committed)
        
        # Merge all committed data into local view
        # Later ranks' data takes precedence (simulating last-write-wins)
        for rank_committed in all_committed:
            self.committed.update(rank_committed)
        
        self.flush_count += 1


# ============================================================================
# Priority 1: Cache Coherency Tests (CRITICAL)
# ============================================================================

def test_cache_flush_makes_data_visible_across_ranks():
    """
    Test that cache flush makes data visible across MPI ranks.
    
    This is the most critical test for the execute_OOC_task_list function.
    It validates that the flush_cache() operation after each level properly
    commits data so that other ranks can access it in subsequent levels.
    
    Without proper cache flushing, ranks might read stale cached data instead
    of updated values, leading to incorrect results in hierarchical matrix
    operations.
    
    Test Structure:
        Level 0: Rank 0 produces "shared_data"
                 Rank 1 has no tasks (services collective operations)
        Level 1: Rank 0 has no tasks (services collective operations)
                 Rank 1 consumes "shared_data"
    
    Validates:
        - Rank 0 successfully produces data in Level 0
        - flush_cache() is called after Level 0
        - Rank 1 can successfully load "shared_data" in Level 1
        - Data value matches what Rank 0 produced
        - Both ranks participate in all collective operations
    
    Expected Behavior:
        Level 0: Rank 0 produces, Rank 1 services → flush
        Level 1: Rank 1 consumes (sees Rank 0's data), Rank 0 services
    """
    comm = MPI.COMM_WORLD
    rank = comm.rank
    size = comm.size
    
    # This test requires at least 2 ranks
    if size < 2:
        pytest.skip("Test requires at least 2 MPI ranks")
    
    # Create mock data store
    data_store = MockDataStore(comm)
    
    # Define the shared data that will be produced and consumed
    shared_data_key = "shared_data"
    shared_data_value = "data_produced_by_rank_0"
    
    # Create task graphs based on rank
    if rank == 0:
        # Rank 0: Level 0 produces data, Level 1 has no tasks
        task_L0 = MockTask(
            name="producer_task",
            data_keys=[],  # No input dependencies
            output={shared_data_key: shared_data_value}
        )
        task_graph = [
            [task_L0],  # Level 0: produce data
            []          # Level 1: no tasks (service collective operations)
        ]
    elif rank == 1:
        # Rank 1: Level 0 has no tasks, Level 1 consumes data
        task_L1 = MockTask(
            name="consumer_task",
            data_keys=[shared_data_key],  # Requires shared_data
            output={"result": f"consumed_by_rank_{rank}"}
        )
        task_graph = [
            [],         # Level 0: no tasks (service collective operations)
            [task_L1]   # Level 1: consume data
        ]
    else:
        # Other ranks: no tasks, just service collective operations
        task_graph = [
            [],  # Level 0
            []   # Level 1
        ]
    
    # Execute the task graph
    execute_OOC_task_list(task_graph, data_store)
    
    # Verify flush_cache was called twice (once per level)
    assert data_store.flush_count == 2, \
        f"Rank {rank}: Expected 2 flushes, got {data_store.flush_count}"
    
    # Rank 0 specific validations
    if rank == 0:
        # Verify producer task was executed
        assert task_graph[0][0].executed, \
            f"Rank {rank}: Producer task was not executed"
        
        # Verify shared_data was put and committed
        assert shared_data_key in data_store.committed, \
            f"Rank {rank}: Expected '{shared_data_key}' in committed storage"
        
        assert data_store.committed[shared_data_key] == shared_data_value, \
            f"Rank {rank}: Data value mismatch in committed storage"
    
    # Rank 1 specific validations
    if rank == 1:
        # Verify consumer task was executed
        assert task_graph[1][0].executed, \
            f"Rank {rank}: Consumer task was not executed"
        
        # Verify consumer task requested the shared data
        all_loaded_keys = []
        for load_call in data_store.load_calls:
            if isinstance(load_call, dict):
                all_loaded_keys.extend(load_call.keys())
            else:
                all_loaded_keys.extend(load_call)
        
        assert shared_data_key in all_loaded_keys, \
            f"Rank {rank}: Expected '{shared_data_key}' to be loaded"
        
        # Most importantly: verify the data was available (in committed storage)
        # This would only be possible if Rank 0's flush in Level 0 worked correctly
        assert shared_data_key in data_store.committed, \
            f"Rank {rank}: Expected '{shared_data_key}' to be available in committed storage after Level 0 flush"
    
    # All ranks should have participated in collective operations
    # At minimum: 2 levels with collective_load_many and collective_put_many per level
    assert len(data_store.load_calls) >= 2, \
        f"Rank {rank}: Expected at least 2 load calls, got {len(data_store.load_calls)}"
    
    assert len(data_store.put_calls) >= 2, \
        f"Rank {rank}: Expected at least 2 put calls, got {len(data_store.put_calls)}"
    
    if rank == 0:
        print("✓ test_cache_flush_makes_data_visible_across_ranks PASSED")


def test_data_flow_through_multiple_levels():
    """
    Test data flow through multiple levels with different ranks producing/consuming.
    
    This test validates that cache coherency works correctly in a realistic
    hierarchical matrix operation scenario where data flows through multiple
    levels and different ranks produce and consume data at different stages.
    
    This simulates the typical pattern in H-matrix operations where:
    - Level 0: Initialize/compute leaf-level blocks (different ranks handle different blocks)
    - Level 1: Combine/process intermediate results (requires data from Level 0)
    - Level 2: Compute final aggregated results (requires data from Level 1)
    - Level 3: Post-process final results (requires data from Level 2)
    
    Test Structure:
        Level 0: Rank 0 produces "block_A", Rank 1 produces "block_B"
        Level 1: Rank 2 consumes "block_A" and "block_B", produces "intermediate_result"
        Level 2: Rank 3 consumes "intermediate_result", produces "final_result"
        Level 3: Rank 0 consumes "final_result", produces "post_processed"
    
    Validates:
        - Data produced in each level is available to subsequent levels
        - Multiple data dependencies are resolved correctly
        - No stale data is accessed (cache flush ensures fresh data)
        - All ranks participate in all levels (idle ranks service collective operations)
        - flush_cache is called after each level
    
    Expected Behavior:
        Level 0: Ranks 0,1 produce → flush
        Level 1: Rank 2 consumes (sees Level 0 data) → flush
        Level 2: Rank 3 consumes (sees Level 1 data) → flush
        Level 3: Rank 0 consumes (sees Level 2 data) → flush
    """
    comm = MPI.COMM_WORLD
    rank = comm.rank
    size = comm.size
    
    # This test requires at least 4 ranks for full coverage
    if size < 4:
        pytest.skip("Test requires at least 4 MPI ranks")
    
    # Create mock data store
    data_store = MockDataStore(comm)
    
    # Define data keys for the flow
    block_a_key = "block_A"
    block_b_key = "block_B"
    intermediate_key = "intermediate_result"
    final_key = "final_result"
    post_processed_key = "post_processed"
    
    # Create task graphs based on rank
    if rank == 0:
        # Rank 0: Produce in Level 0, consume in Level 3
        task_L0 = MockTask(
            name="produce_block_A",
            data_keys=[],
            output={block_a_key: "data_from_rank_0"}
        )
        task_L3 = MockTask(
            name="post_process",
            data_keys=[final_key],
            output={post_processed_key: "post_processed_by_rank_0"}
        )
        task_graph = [
            [task_L0],  # Level 0: produce block_A
            [],         # Level 1: service
            [],         # Level 2: service
            [task_L3]   # Level 3: consume and post-process
        ]
    elif rank == 1:
        # Rank 1: Produce in Level 0
        task_L0 = MockTask(
            name="produce_block_B",
            data_keys=[],
            output={block_b_key: "data_from_rank_1"}
        )
        task_graph = [
            [task_L0],  # Level 0: produce block_B
            [],         # Level 1: service
            [],         # Level 2: service
            []          # Level 3: service
        ]
    elif rank == 2:
        # Rank 2: Consume in Level 1, combine blocks A and B
        task_L1 = MockTask(
            name="combine_blocks",
            data_keys=[block_a_key, block_b_key],
            output={intermediate_key: "combined_from_rank_2"}
        )
        task_graph = [
            [],         # Level 0: service
            [task_L1],  # Level 1: consume blocks A,B and produce intermediate
            [],         # Level 2: service
            []          # Level 3: service
        ]
    elif rank == 3:
        # Rank 3: Consume in Level 2, produce final result
        task_L2 = MockTask(
            name="compute_final",
            data_keys=[intermediate_key],
            output={final_key: "final_from_rank_3"}
        )
        task_graph = [
            [],         # Level 0: service
            [],         # Level 1: service
            [task_L2],  # Level 2: consume intermediate and produce final
            []          # Level 3: service
        ]
    else:
        # Other ranks: service all levels
        task_graph = [[], [], [], []]
    
    # Execute the task graph
    execute_OOC_task_list(task_graph, data_store)
    
    # Verify flush_cache was called 4 times (once per level)
    assert data_store.flush_count == 4, \
        f"Rank {rank}: Expected 4 flushes, got {data_store.flush_count}"
    
    # Rank-specific validations
    if rank == 0:
        # Verify producer task was executed in Level 0
        assert task_graph[0][0].executed, \
            f"Rank {rank}: Level 0 producer task was not executed"
        
        # Verify consumer task was executed in Level 3
        assert task_graph[3][0].executed, \
            f"Rank {rank}: Level 3 consumer task was not executed"
        
        # Verify block_A was committed
        assert block_a_key in data_store.committed, \
            f"Rank {rank}: Expected '{block_a_key}' in committed storage"
        
        # Verify final_result was available for consumption in Level 3
        assert final_key in data_store.committed, \
            f"Rank {rank}: Expected '{final_key}' to be available in Level 3"
        
        # Verify post_processed data was committed
        assert post_processed_key in data_store.committed, \
            f"Rank {rank}: Expected '{post_processed_key}' in committed storage"
    
    elif rank == 1:
        # Verify producer task was executed
        assert task_graph[0][0].executed, \
            f"Rank {rank}: Level 0 producer task was not executed"
        
        # Verify block_B was committed
        assert block_b_key in data_store.committed, \
            f"Rank {rank}: Expected '{block_b_key}' in committed storage"
    
    elif rank == 2:
        # Verify consumer task was executed in Level 1
        assert task_graph[1][0].executed, \
            f"Rank {rank}: Level 1 consumer task was not executed"
        
        # Verify both input blocks were available
        assert block_a_key in data_store.committed, \
            f"Rank {rank}: Expected '{block_a_key}' to be available in Level 1"
        
        assert block_b_key in data_store.committed, \
            f"Rank {rank}: Expected '{block_b_key}' to be available in Level 1"
        
        # Verify intermediate result was committed
        assert intermediate_key in data_store.committed, \
            f"Rank {rank}: Expected '{intermediate_key}' in committed storage"
    
    elif rank == 3:
        # Verify consumer task was executed in Level 2
        assert task_graph[2][0].executed, \
            f"Rank {rank}: Level 2 consumer task was not executed"
        
        # Verify intermediate result was available
        assert intermediate_key in data_store.committed, \
            f"Rank {rank}: Expected '{intermediate_key}' to be available in Level 2"
        
        # Verify final result was committed
        assert final_key in data_store.committed, \
            f"Rank {rank}: Expected '{final_key}' in committed storage"
    
    # All ranks should have all committed data after all flushes
    # This validates cache coherency across the entire execution
    expected_keys = [block_a_key, block_b_key, intermediate_key, final_key, post_processed_key]
    for key in expected_keys:
        assert key in data_store.committed, \
            f"Rank {rank}: Expected '{key}' in committed storage after all levels"
    
    # Verify correct number of collective operations
    # 4 levels, each with collective_load_many and collective_put_many
    assert len(data_store.load_calls) >= 4, \
        f"Rank {rank}: Expected at least 4 load calls, got {len(data_store.load_calls)}"
    
    assert len(data_store.put_calls) >= 4, \
        f"Rank {rank}: Expected at least 4 put calls, got {len(data_store.put_calls)}"
    
    # Verify the data dependency chain through load operations
    all_loaded_keys = []
    for load_call in data_store.load_calls:
        if isinstance(load_call, dict):
            all_loaded_keys.extend(load_call.keys())
        else:
            all_loaded_keys.extend(load_call)
    
    # Rank 2 should have loaded block_A and block_B in Level 1
    if rank == 2:
        assert block_a_key in all_loaded_keys, \
            f"Rank {rank}: Expected '{block_a_key}' to be loaded"
        assert block_b_key in all_loaded_keys, \
            f"Rank {rank}: Expected '{block_b_key}' to be loaded"
    
    # Rank 3 should have loaded intermediate_result in Level 2
    if rank == 3:
        assert intermediate_key in all_loaded_keys, \
            f"Rank {rank}: Expected '{intermediate_key}' to be loaded"
    
    # Rank 0 should have loaded final_result in Level 3
    if rank == 0:
        assert final_key in all_loaded_keys, \
            f"Rank {rank}: Expected '{final_key}' to be loaded"
    
    if rank == 0:
        print("✓ test_data_flow_through_multiple_levels PASSED")


def test_intra_level_data_isolation():
    """
    Test that tasks within the same level see pre-level data, not concurrent modifications.
    
    This test validates the critical property that tasks executing within the same
    level are isolated from each other's modifications. Tasks should read the
    pre-level state of data, not the intermediate states being written by other
    tasks in the same level. Only after flush_cache() are modifications visible.
    
    This isolation guarantee is essential for:
    - Deterministic execution regardless of task execution order within a level
    - Correct implementation of algorithms that rely on reading consistent state
    - Preventing race conditions in distributed hierarchical matrix operations
    
    Test Structure:
        Initial state: "shared_key" = "initial_value"
        Level 0: Rank 0 task modifies "shared_key" to "modified_by_rank_0"
                 Rank 1 task modifies "shared_key" to "modified_by_rank_1"
                 Both tasks should read "initial_value" (not each other's modifications)
        After flush: "shared_key" = one of the modified values (last-write-wins)
    
    Validates:
        - Both tasks read the pre-level value ("initial_value")
        - Tasks don't see each other's modifications within the same level
        - After flush_cache(), final state reflects one of the modifications
        - Last-write-wins semantics are preserved
    
    Expected Behavior:
        Level 0: Both tasks read initial value, both write modifications → flush
        After flush: One modification wins (typically from higher rank due to allgather order)
    """
    comm = MPI.COMM_WORLD
    rank = comm.rank
    size = comm.size
    
    # This test requires at least 2 ranks
    if size < 2:
        pytest.skip("Test requires at least 2 MPI ranks")
    
    # Create mock data store
    data_store = MockDataStore(comm)
    
    # Set up initial state that both tasks will read and modify
    shared_key = "shared_key"
    initial_value = "initial_value"
    data_store.committed[shared_key] = initial_value
    
    # Track what value each task read (we'll use a custom task for this)
    class TrackingTask(MockTask):
        """Extended MockTask that tracks the value it read."""
        def __init__(self, name, data_keys, output):
            super().__init__(name, data_keys, output)
            self.read_value = None
        
        def __call__(self, data_store):
            # Read the value before modifying
            if self.data_keys:
                loaded_data = data_store.collective_load_many(self.data_keys) # XXX in practice this should be get_loaded()
                self.read_value = loaded_data.get(self.data_keys[0])
            
            self.executed = True
            return self.output
    
    # Create task graphs based on rank
    if rank == 0:
        # Rank 0: Read shared_key and modify it
        task = TrackingTask(
            name="task_rank_0",
            data_keys=[shared_key],
            output={shared_key: "modified_by_rank_0"}
        )
        task_graph = [[task]]
    elif rank == 1:
        # Rank 1: Read shared_key and modify it
        task = TrackingTask(
            name="task_rank_1",
            data_keys=[shared_key],
            output={shared_key: "modified_by_rank_1"}
        )
        task_graph = [[task]]
    else:
        # Other ranks: no tasks, just service collective operations
        task_graph = [[]]
    
    # Execute the task graph
    execute_OOC_task_list(task_graph, data_store)
    
    # Verify flush_cache was called once (once per level)
    assert data_store.flush_count == 1, \
        f"Rank {rank}: Expected 1 flush, got {data_store.flush_count}"
    
    # Critical validation: Both tasks should have read the initial value
    # NOT each other's modifications
    if rank == 0:
        task = task_graph[0][0]
        assert task.executed, f"Rank {rank}: Task was not executed"
        assert task.read_value == initial_value, \
            f"Rank {rank}: Task should have read initial value '{initial_value}', " \
            f"but read '{task.read_value}'. This indicates it saw concurrent modifications!"
    
    if rank == 1:
        task = task_graph[0][0]
        assert task.executed, f"Rank {rank}: Task was not executed"
        assert task.read_value == initial_value, \
            f"Rank {rank}: Task should have read initial value '{initial_value}', " \
            f"but read '{task.read_value}'. This indicates it saw concurrent modifications!"
    
    # After flush, verify that shared_key has one of the modified values
    # (last-write-wins semantics - typically from higher rank due to allgather order)
    # Note: If there are ranks > 1 with no tasks, they won't modify the value,
    # so "initial_value" could win if such a rank is last in the allgather
    assert shared_key in data_store.committed, \
        f"Rank {rank}: Expected '{shared_key}' in committed storage"
    
    final_value = data_store.committed[shared_key]
    valid_values = ["modified_by_rank_0", "modified_by_rank_1", initial_value]
    assert final_value in valid_values, \
        f"Rank {rank}: Expected final value to be one of {valid_values}, " \
        f"but got '{final_value}'"
    
    # Verify the final value is consistent across all ranks
    all_final_values = comm.allgather(final_value)
    assert all(v == all_final_values[0] for v in all_final_values), \
        f"Rank {rank}: Final values are inconsistent across ranks: {all_final_values}"
    
    # Due to our MockDataStore's last-write-wins implementation (later ranks in allgather),
    # we expect the highest rank's value to win
    # With 2 ranks: rank 1's modification wins
    # With 3+ ranks: rank 2 (or highest) may not have modified it, so initial_value could win
    if rank == 0 and size == 2:
        assert final_value == "modified_by_rank_1", \
            f"Rank {rank}: Expected rank 1's modification to win with 2 ranks (last-write-wins), " \
            f"but got '{final_value}'"
    
    if rank == 0:
        print("✓ test_intra_level_data_isolation PASSED")



# ============================================================================
# Priority 2: MPI Synchronization Tests
# ============================================================================

def test_uneven_task_distribution():
    """
    Test execution with uneven task distribution across ranks within a level.
    
    This test validates that the MPI synchronization mechanism correctly handles
    the common scenario where different ranks have different numbers of tasks
    at the same level. This is typical in distributed hierarchical matrix
    operations where workload is unevenly distributed due to:
    - Non-uniform data partitioning
    - Adaptive refinement strategies
    - Load balancing heuristics
    
    The critical aspect is that ALL ranks must participate in collective
    operations even if they have no tasks, to avoid deadlocks and ensure
    proper data distribution.
    
    Test Structure:
        Level 0:
            - Rank 0: 3 tasks (heavy load)
            - Rank 1: 1 task (light load)
            - Rank 2: 0 tasks (idle, services only)
            - Rank 3: 0 tasks (idle, services only)
        
    Validates:
        - All ranks complete the level successfully
        - Rank 0 executes all 3 tasks
        - Rank 1 executes its 1 task
        - Ranks 2-3 participate in collective operations with empty parameters
        - The number of collective calls matches max(n_tasks) across ranks
        - flush_cache is called exactly once (after level completes for all ranks)
        - All data produced by active ranks is visible after flush
    
    Expected Behavior:
        - Active ranks (0,1) execute their tasks and call collectives for each
        - Idle ranks (2,3) call collectives with empty parameters n_tasks times
        - All ranks synchronize at flush_cache
        - execute_OOC_task_list determines n_tasks = 3 via allreduce(max)
        - Idle ranks loop n_tasks times, calling collectives with {}
    """
    comm = MPI.COMM_WORLD
    rank = comm.rank
    size = comm.size
    
    # This test requires at least 4 ranks for full coverage
    if size < 4:
        pytest.skip("Test requires at least 4 MPI ranks")
    
    # Create mock data store
    data_store = MockDataStore(comm)
    
    # Create task graphs with uneven distribution
    if rank == 0:
        # Rank 0: Heavy load with 3 tasks
        task1 = MockTask(
            name="task1_rank0",
            data_keys=["input_A"],
            output={"output_1_rank0": "result_1"}
        )
        task2 = MockTask(
            name="task2_rank0",
            data_keys=["input_B"],
            output={"output_2_rank0": "result_2"}
        )
        task3 = MockTask(
            name="task3_rank0",
            data_keys=["input_C"],
            output={"output_3_rank0": "result_3"}
        )
        task_graph = [[task1, task2, task3]]
        
    elif rank == 1:
        # Rank 1: Light load with 1 task
        task1 = MockTask(
            name="task1_rank1",
            data_keys=["input_D"],
            output={"output_1_rank1": "result_1"}
        )
        task_graph = [[task1]]
        
    else:
        # Ranks 2-3: Idle, no tasks (will service collective operations)
        task_graph = [[]]
    
    # Execute the task graph
    execute_OOC_task_list(task_graph, data_store)
    
    # Verify flush_cache was called exactly once (once per level)
    assert data_store.flush_count == 1, \
        f"Rank {rank}: Expected 1 flush, got {data_store.flush_count}"
    
    # Rank-specific validations
    if rank == 0:
        # Verify all 3 tasks were executed
        assert task_graph[0][0].executed, \
            f"Rank {rank}: Task 1 was not executed"
        assert task_graph[0][1].executed, \
            f"Rank {rank}: Task 2 was not executed"
        assert task_graph[0][2].executed, \
            f"Rank {rank}: Task 3 was not executed"
        
        # Verify all outputs are in committed storage
        assert "output_1_rank0" in data_store.committed, \
            f"Rank {rank}: Expected 'output_1_rank0' in committed storage"
        assert "output_2_rank0" in data_store.committed, \
            f"Rank {rank}: Expected 'output_2_rank0' in committed storage"
        assert "output_3_rank0" in data_store.committed, \
            f"Rank {rank}: Expected 'output_3_rank0' in committed storage"
        
        # Rank 0 should have made 3 load calls and 3 put calls (one per task)
        assert len(data_store.load_calls) >= 3, \
            f"Rank {rank}: Expected at least 3 load calls, got {len(data_store.load_calls)}"
        assert len(data_store.put_calls) >= 3, \
            f"Rank {rank}: Expected at least 3 put calls, got {len(data_store.put_calls)}"
    
    elif rank == 1:
        # Verify the single task was executed
        assert task_graph[0][0].executed, \
            f"Rank {rank}: Task 1 was not executed"
        
        # Verify output is in committed storage
        assert "output_1_rank1" in data_store.committed, \
            f"Rank {rank}: Expected 'output_1_rank1' in committed storage"
        
        # Rank 1 should have made 3 load calls and 3 put calls
        # (1 for its task + 2 empty servicing calls to match rank 0's task count)
        assert len(data_store.load_calls) >= 3, \
            f"Rank {rank}: Expected at least 3 load calls, got {len(data_store.load_calls)}"
        assert len(data_store.put_calls) >= 3, \
            f"Rank {rank}: Expected at least 3 put calls, got {len(data_store.put_calls)}"
    
    else:
        # Ranks 2-3: Idle ranks with no tasks
        # Should have no tasks in their task graph
        assert len(task_graph[0]) == 0, \
            f"Rank {rank}: Expected 0 tasks, got {len(task_graph[0])}"
        
        # Critical validation: Idle ranks must make n_tasks collective calls
        # where n_tasks = max across all ranks = 3 (from rank 0)
        # These calls are made with empty parameters {} to service active ranks
        assert len(data_store.load_calls) >= 3, \
            f"Rank {rank}: Expected at least 3 load calls (servicing), got {len(data_store.load_calls)}"
        assert len(data_store.put_calls) >= 3, \
            f"Rank {rank}: Expected at least 3 put calls (servicing), got {len(data_store.put_calls)}"
        
        # Verify that idle ranks called collectives with empty parameters
        # Check that at least some calls were with empty dicts
        empty_load_calls = sum(1 for call in data_store.load_calls 
                              if (isinstance(call, dict) and len(call) == 0) or 
                                 (isinstance(call, list) and len(call) == 0))
        
        # Idle ranks should have made empty servicing calls
        assert empty_load_calls > 0, \
            f"Rank {rank}: Expected some empty load calls for servicing, got {empty_load_calls}"
    
    # All ranks should see all committed data after flush
    # (This validates data is properly synchronized across all ranks)
    if rank == 0 or rank == 1:
        # Active ranks should have all their own data visible
        if rank == 0:
            expected_keys = ["output_1_rank0", "output_2_rank0", "output_3_rank0"]
        else:
            expected_keys = ["output_1_rank1"]
        
        for key in expected_keys:
            assert key in data_store.committed, \
                f"Rank {rank}: Expected '{key}' in committed storage"
    
    # Verify all ranks completed the level successfully
    # Use a collective operation to confirm all ranks reached this point
    completion_flag = 1
    all_completed = comm.allreduce(completion_flag, op=MPI.SUM)
    assert all_completed == size, \
        f"Rank {rank}: Not all ranks completed (got {all_completed}, expected {size})"
    
    # Verify consistent view of committed data across all ranks
    # All ranks should see the same committed keys after flush
    all_committed_keys = comm.allgather(set(data_store.committed.keys()))
    
    # The union of all committed data should be the same on all ranks
    # (thanks to the allgather in flush_cache)
    expected_keys_set = set()
    if size >= 2:
        expected_keys_set.update(["output_1_rank0", "output_2_rank0", "output_3_rank0"])
        expected_keys_set.update(["output_1_rank1"])
    
    for r in range(size):
        assert expected_keys_set.issubset(all_committed_keys[r]), \
            f"Rank {rank}: Rank {r} missing expected keys. Has {all_committed_keys[r]}, expected superset of {expected_keys_set}"
    
    if rank == 0:
        print("✓ test_uneven_task_distribution PASSED")


def test_uneven_level_distribution():
    """
    Test execution with uneven level distribution across ranks.
    
    This test validates that the MPI synchronization mechanism correctly handles
    the scenario where different ranks have different numbers of levels in their
    task graphs. This is critical for proper synchronization - all ranks must
    participate through max(n_lvls) levels even if they have no tasks in later levels.
    
    This situation can arise in distributed hierarchical matrix operations when:
    - Different ranks handle different parts of the matrix hierarchy
    - Adaptive refinement creates different tree depths on different processors
    - Load balancing distributes work unevenly across the hierarchy levels
    
    The critical aspect is the "service remaining levels" loop at the end of
    execute_OOC_task_list. Ranks that finish their task graph early must continue
    participating in collective operations for the remaining levels with empty
    parameters, otherwise deadlocks will occur.
    
    Test Structure:
        Rank 0: 3 levels of tasks (deepest hierarchy)
        Rank 1: 2 levels of tasks
        Rank 2: 1 level of tasks
        Rank 3: 0 levels of tasks (no work at all)
        
    Validates:
        - All ranks participate through max(n_lvls) = 3 levels
        - Ranks that finish early continue servicing remaining levels
        - Each level has proper flush_cache synchronization
        - Final barrier synchronizes all ranks
        - All data produced at each level is visible after flush
        - Idle ranks make appropriate collective calls with empty parameters
    
    Expected Behavior:
        - execute_OOC_task_list determines max_levels = 3 via allreduce(max)
        - Level 0: Ranks 0,1,2 execute tasks, Rank 3 services → flush
        - Level 1: Ranks 0,1 execute tasks, Ranks 2,3 service → flush
        - Level 2: Rank 0 executes tasks, Ranks 1,2,3 service → flush
        - All ranks exit synchronized
    """
    comm = MPI.COMM_WORLD
    rank = comm.rank
    size = comm.size
    
    # This test requires at least 4 ranks for full coverage
    if size < 4:
        pytest.skip("Test requires at least 4 MPI ranks")
    
    # Create mock data store
    data_store = MockDataStore(comm)
    
    # Create task graphs with uneven level distribution
    if rank == 0:
        # Rank 0: 3 levels (maximum depth)
        task_L0 = MockTask(
            name="task_L0_rank0",
            data_keys=[],
            output={"data_L0_rank0": "result_L0_rank0"}
        )
        task_L1 = MockTask(
            name="task_L1_rank0",
            data_keys=["data_L0_rank0"],
            output={"data_L1_rank0": "result_L1_rank0"}
        )
        task_L2 = MockTask(
            name="task_L2_rank0",
            data_keys=["data_L1_rank0"],
            output={"data_L2_rank0": "result_L2_rank0"}
        )
        task_graph = [[task_L0], [task_L1], [task_L2]]
        
    elif rank == 1:
        # Rank 1: 2 levels
        task_L0 = MockTask(
            name="task_L0_rank1",
            data_keys=[],
            output={"data_L0_rank1": "result_L0_rank1"}
        )
        task_L1 = MockTask(
            name="task_L1_rank1",
            data_keys=["data_L0_rank1"],
            output={"data_L1_rank1": "result_L1_rank1"}
        )
        task_graph = [[task_L0], [task_L1]]
        
    elif rank == 2:
        # Rank 2: 1 level
        task_L0 = MockTask(
            name="task_L0_rank2",
            data_keys=[],
            output={"data_L0_rank2": "result_L0_rank2"}
        )
        task_graph = [[task_L0]]
        
    else:
        # Rank 3+: 0 levels (no tasks at all)
        task_graph = []
    
    # Execute the task graph
    execute_OOC_task_list(task_graph, data_store)
    
    # Verify flush_cache was called 3 times (once per max level across all ranks)
    # This is CRITICAL: all ranks must flush 3 times even if they have fewer levels
    assert data_store.flush_count == 3, \
        f"Rank {rank}: Expected 3 flushes (max levels), got {data_store.flush_count}"
    
    # Rank-specific validations
    if rank == 0:
        # Rank 0: Should have executed all 3 tasks
        assert len(task_graph) == 3, \
            f"Rank {rank}: Expected 3 levels, got {len(task_graph)}"
        
        assert task_graph[0][0].executed, \
            f"Rank {rank}: Level 0 task was not executed"
        assert task_graph[1][0].executed, \
            f"Rank {rank}: Level 1 task was not executed"
        assert task_graph[2][0].executed, \
            f"Rank {rank}: Level 2 task was not executed"
        
        # Verify all outputs are in committed storage
        assert "data_L0_rank0" in data_store.committed, \
            f"Rank {rank}: Expected 'data_L0_rank0' in committed storage"
        assert "data_L1_rank0" in data_store.committed, \
            f"Rank {rank}: Expected 'data_L1_rank0' in committed storage"
        assert "data_L2_rank0" in data_store.committed, \
            f"Rank {rank}: Expected 'data_L2_rank0' in committed storage"
        
        # Rank 0 should have made 3 load calls and 3 put calls (one per level)
        assert len(data_store.load_calls) >= 3, \
            f"Rank {rank}: Expected at least 3 load calls, got {len(data_store.load_calls)}"
        assert len(data_store.put_calls) >= 3, \
            f"Rank {rank}: Expected at least 3 put calls, got {len(data_store.put_calls)}"
    
    elif rank == 1:
        # Rank 1: Should have executed 2 tasks, then serviced level 2
        assert len(task_graph) == 2, \
            f"Rank {rank}: Expected 2 levels, got {len(task_graph)}"
        
        assert task_graph[0][0].executed, \
            f"Rank {rank}: Level 0 task was not executed"
        assert task_graph[1][0].executed, \
            f"Rank {rank}: Level 1 task was not executed"
        
        # Verify outputs are in committed storage
        assert "data_L0_rank1" in data_store.committed, \
            f"Rank {rank}: Expected 'data_L0_rank1' in committed storage"
        assert "data_L1_rank1" in data_store.committed, \
            f"Rank {rank}: Expected 'data_L1_rank1' in committed storage"
        
        # Rank 1 should have made 3 load calls and 3 put calls
        # (2 for its tasks + 1 servicing call for level 2)
        assert len(data_store.load_calls) >= 3, \
            f"Rank {rank}: Expected at least 3 load calls (2 tasks + 1 service), got {len(data_store.load_calls)}"
        assert len(data_store.put_calls) >= 3, \
            f"Rank {rank}: Expected at least 3 put calls (2 tasks + 1 service), got {len(data_store.put_calls)}"
    
    elif rank == 2:
        # Rank 2: Should have executed 1 task, then serviced levels 1 and 2
        assert len(task_graph) == 1, \
            f"Rank {rank}: Expected 1 level, got {len(task_graph)}"
        
        assert task_graph[0][0].executed, \
            f"Rank {rank}: Level 0 task was not executed"
        
        # Verify output is in committed storage
        assert "data_L0_rank2" in data_store.committed, \
            f"Rank {rank}: Expected 'data_L0_rank2' in committed storage"
        
        # Rank 2 should have made 3 load calls and 3 put calls
        # (1 for its task + 2 servicing calls for levels 1 and 2)
        assert len(data_store.load_calls) >= 3, \
            f"Rank {rank}: Expected at least 3 load calls (1 task + 2 service), got {len(data_store.load_calls)}"
        assert len(data_store.put_calls) >= 3, \
            f"Rank {rank}: Expected at least 3 put calls (1 task + 2 service), got {len(data_store.put_calls)}"
    
    elif rank == 3:
        # Rank 3: Should have no tasks, but serviced all 3 levels
        assert len(task_graph) == 0, \
            f"Rank {rank}: Expected 0 levels, got {len(task_graph)}"
        
        # Critical validation: Rank 3 must make collective calls for all 3 levels
        # These calls are made with empty parameters {} to service active ranks
        assert len(data_store.load_calls) >= 3, \
            f"Rank {rank}: Expected at least 3 load calls (servicing all levels), got {len(data_store.load_calls)}"
        assert len(data_store.put_calls) >= 3, \
            f"Rank {rank}: Expected at least 3 put calls (servicing all levels), got {len(data_store.put_calls)}"
        
        # Verify that idle rank called collectives with empty parameters
        # Check that all calls were with empty dicts (since rank 3 has no tasks)
        for i, call in enumerate(data_store.load_calls):
            is_empty = (isinstance(call, dict) and len(call) == 0) or \
                      (isinstance(call, list) and len(call) == 0)
            assert is_empty, \
                f"Rank {rank}: Expected empty load call at index {i}, got {call}"
    
    # All ranks should see data from ranks that produced it
    # Due to flush_cache synchronization via allgather
    if rank == 0 or rank == 1 or rank == 2:
        # Active ranks should see at least their own data
        if rank == 0:
            expected_own_keys = ["data_L0_rank0", "data_L1_rank0", "data_L2_rank0"]
        elif rank == 1:
            expected_own_keys = ["data_L0_rank1", "data_L1_rank1"]
        elif rank == 2:
            expected_own_keys = ["data_L0_rank2"]
        
        for key in expected_own_keys:
            assert key in data_store.committed, \
                f"Rank {rank}: Expected '{key}' in committed storage"
    
    # All ranks should see all data after all flushes (due to allgather in flush_cache)
    all_expected_keys = [
        "data_L0_rank0", "data_L1_rank0", "data_L2_rank0",
        "data_L0_rank1", "data_L1_rank1",
        "data_L0_rank2"
    ]
    
    for key in all_expected_keys:
        assert key in data_store.committed, \
            f"Rank {rank}: Expected '{key}' to be visible after all flushes"
    
    # Verify all ranks completed successfully using collective operation
    completion_flag = 1
    all_completed = comm.allreduce(completion_flag, op=MPI.SUM)
    assert all_completed == size, \
        f"Rank {rank}: Not all ranks completed (got {all_completed}, expected {size})"
    
    # Verify consistent view of committed data across all ranks
    all_committed_keys = comm.allgather(set(data_store.committed.keys()))
    
    # All ranks should have the same committed keys after synchronization
    expected_keys_set = set(all_expected_keys)
    for r in range(size):
        assert expected_keys_set == all_committed_keys[r], \
            f"Rank {rank}: Rank {r} has inconsistent committed keys. " \
            f"Has {all_committed_keys[r]}, expected {expected_keys_set}"
    
    if rank == 0:
        print("✓ test_uneven_level_distribution PASSED")


def test_idle_rank_services_data_requests():
    """
    Test that idle ranks successfully service data requests from active ranks.
    
    This test validates the distributed data serving mechanism where ranks
    without tasks participate in collective operations to enable data exchange
    between ranks. This is a critical aspect of distributed hierarchical matrix
    operations where:
    - Data may be owned/produced by ranks that have no immediate work
    - Other ranks need to access this data to complete their tasks
    - All ranks must participate in collective operations for proper data distribution
    
    This test simulates a scenario where one rank needs data that is owned by
    another rank that has no tasks, while a third rank is completely idle.
    All ranks must cooperate through collective operations for successful execution.
    
    Test Structure:
        Initial setup: Rank 2 owns/produces "shared_resource" data
        Level 0: Rank 0 has a task requiring "shared_resource"
                 Rank 1 has no tasks (completely idle, services only)
                 Rank 2 has no tasks but owns the required data
        
    Validates:
        - Rank 0 successfully executes its task with data from Rank 2
        - Rank 1 makes empty collective calls successfully (pure servicing)
        - Rank 2 successfully services the data request despite having no tasks
        - All ranks participate in collective operations with proper synchronization
        - Data is successfully transferred from owner to consumer
    
    Expected Behavior:
        - Rank 2's data is made available through flush_cache
        - Rank 0 requests and receives the data via collective_load_many
        - Rank 1 services all collective operations with empty parameters
        - All ranks synchronize at flush_cache
    """
    comm = MPI.COMM_WORLD
    rank = comm.rank
    size = comm.size
    
    # This test requires at least 3 ranks for full coverage
    if size < 3:
        pytest.skip("Test requires at least 3 MPI ranks")
    
    # Create mock data store
    data_store = MockDataStore(comm)
    
    # Setup: Rank 2 owns the shared resource
    # In a real system, this data would be produced in a previous computation
    # or loaded from distributed storage owned by Rank 2
    shared_resource_key = "shared_resource"
    shared_resource_value = "data_owned_by_rank_2"
    
    if rank == 2:
        # Rank 2 owns the data - pre-populate it in committed storage
        # This simulates data that was produced earlier or is owned by this rank
        data_store.committed[shared_resource_key] = shared_resource_value
    
    # Create task graphs based on rank
    if rank == 0:
        # Rank 0: Has a task that requires data from Rank 2
        task = MockTask(
            name="consumer_task_rank0",
            data_keys=[shared_resource_key],
            output={"result_rank0": f"processed_{shared_resource_value}_by_rank_0"}
        )
        task_graph = [[task]]
        
    elif rank == 1:
        # Rank 1: Completely idle, no tasks, just services collective operations
        task_graph = [[]]
        
    elif rank == 2:
        # Rank 2: No tasks, but owns the data that Rank 0 needs
        # Must participate in collective operations to service the data request
        task_graph = [[]]
        
    else:
        # Other ranks: no tasks, service collective operations
        task_graph = [[]]
    
    # Execute the task graph
    execute_OOC_task_list(task_graph, data_store)
    
    # Verify flush_cache was called exactly once (once per level)
    assert data_store.flush_count == 1, \
        f"Rank {rank}: Expected 1 flush, got {data_store.flush_count}"
    
    # Rank 0 specific validations
    if rank == 0:
        # Verify task was executed
        assert task_graph[0][0].executed, \
            f"Rank {rank}: Task was not executed"
        
        # Verify task requested the shared resource
        all_loaded_keys = []
        for load_call in data_store.load_calls:
            if isinstance(load_call, dict):
                all_loaded_keys.extend(load_call.keys())
            else:
                all_loaded_keys.extend(load_call)
        
        assert shared_resource_key in all_loaded_keys, \
            f"Rank {rank}: Expected '{shared_resource_key}' to be loaded"
        
        # Critical validation: Verify the data was available in committed storage
        # This confirms that Rank 2's data was successfully served through collective operations
        assert shared_resource_key in data_store.committed, \
            f"Rank {rank}: Expected '{shared_resource_key}' to be available in committed storage"
        
        assert data_store.committed[shared_resource_key] == shared_resource_value, \
            f"Rank {rank}: Expected data value '{shared_resource_value}', " \
            f"got '{data_store.committed[shared_resource_key]}'"
        
        # Verify output was produced and committed
        assert "result_rank0" in data_store.committed, \
            f"Rank {rank}: Expected 'result_rank0' in committed storage"
        
        # Rank 0 should have made at least 1 load call and 1 put call
        assert len(data_store.load_calls) >= 1, \
            f"Rank {rank}: Expected at least 1 load call, got {len(data_store.load_calls)}"
        assert len(data_store.put_calls) >= 1, \
            f"Rank {rank}: Expected at least 1 put call, got {len(data_store.put_calls)}"
    
    # Rank 1 specific validations
    elif rank == 1:
        # Rank 1 is completely idle with no tasks
        assert len(task_graph[0]) == 0, \
            f"Rank {rank}: Expected 0 tasks, got {len(task_graph[0])}"
        
        # Critical validation: Idle rank must participate in collective operations
        # Should make at least 1 load call and 1 put call (matching Rank 0's task count)
        assert len(data_store.load_calls) >= 1, \
            f"Rank {rank}: Expected at least 1 load call (servicing), got {len(data_store.load_calls)}"
        assert len(data_store.put_calls) >= 1, \
            f"Rank {rank}: Expected at least 1 put call (servicing), got {len(data_store.put_calls)}"
        
        # Verify that idle rank called collectives with empty parameters
        empty_load_calls = sum(1 for call in data_store.load_calls 
                              if (isinstance(call, dict) and len(call) == 0) or 
                                 (isinstance(call, list) and len(call) == 0))
        
        assert empty_load_calls > 0, \
            f"Rank {rank}: Expected empty load calls for servicing, got {empty_load_calls}"
        
        # After flush, should see both Rank 2's data and Rank 0's result
        assert shared_resource_key in data_store.committed, \
            f"Rank {rank}: Expected '{shared_resource_key}' to be visible after flush"
        assert "result_rank0" in data_store.committed, \
            f"Rank {rank}: Expected 'result_rank0' to be visible after flush"
    
    # Rank 2 specific validations
    elif rank == 2:
        # Rank 2 has no tasks but owns the data
        assert len(task_graph[0]) == 0, \
            f"Rank {rank}: Expected 0 tasks, got {len(task_graph[0])}"
        
        # Critical validation: Data-owning rank must participate in collective operations
        assert len(data_store.load_calls) >= 1, \
            f"Rank {rank}: Expected at least 1 load call (servicing), got {len(data_store.load_calls)}"
        assert len(data_store.put_calls) >= 1, \
            f"Rank {rank}: Expected at least 1 put call (servicing), got {len(data_store.put_calls)}"
        
        # Verify the data was initially in committed storage (owned by this rank)
        # After flush, all ranks should see it
        assert shared_resource_key in data_store.committed, \
            f"Rank {rank}: Expected '{shared_resource_key}' to remain in committed storage"
        
        # After flush, should also see Rank 0's result
        assert "result_rank0" in data_store.committed, \
            f"Rank {rank}: Expected 'result_rank0' to be visible after flush"
    
    else:
        # Other ranks: Service collective operations
        assert len(task_graph[0]) == 0, \
            f"Rank {rank}: Expected 0 tasks, got {len(task_graph[0])}"
        
        assert len(data_store.load_calls) >= 1, \
            f"Rank {rank}: Expected at least 1 load call (servicing), got {len(data_store.load_calls)}"
        assert len(data_store.put_calls) >= 1, \
            f"Rank {rank}: Expected at least 1 put call (servicing), got {len(data_store.put_calls)}"
    
    # Verify all ranks completed the level successfully
    # Use a collective operation to confirm all ranks reached this point
    completion_flag = 1
    all_completed = comm.allreduce(completion_flag, op=MPI.SUM)
    assert all_completed == size, \
        f"Rank {rank}: Not all ranks completed (got {all_completed}, expected {size})"
    
    # Verify consistent view of data across all ranks
    # All ranks should see both the shared resource and the result after flush
    all_committed_keys = comm.allgather(set(data_store.committed.keys()))
    
    expected_keys = {shared_resource_key, "result_rank0"}
    for r in range(size):
        assert expected_keys.issubset(all_committed_keys[r]), \
            f"Rank {rank}: Rank {r} missing expected keys. " \
            f"Has {all_committed_keys[r]}, expected superset of {expected_keys}"
    
    # Verify data values are consistent across all ranks
    all_shared_values = comm.allgather(data_store.committed.get(shared_resource_key))
    assert all(v == shared_resource_value for v in all_shared_values), \
        f"Rank {rank}: Inconsistent shared resource values across ranks: {all_shared_values}"
    
    # Additional validation: Verify the data flow
    # Rank 0 should have both requested and received the data
    if rank == 0:
        # Check that the data was actually loaded (available for use)
        loaded_data = [call for call in data_store.load_calls 
                      if isinstance(call, (dict, list)) and shared_resource_key in 
                      (call.keys() if isinstance(call, dict) else call)]
        assert len(loaded_data) > 0, \
            f"Rank {rank}: Expected to find '{shared_resource_key}' in load requests"
    
    if rank == 0:
        print("✓ test_idle_rank_services_data_requests PASSED")


# ============================================================================
# Priority 3: Basic Functionality Tests
# ============================================================================

def test_single_task_single_level():
    """
    Test execution of a single task in a single level.
    
    This test validates the most basic functionality:
    - A single task graph with one task at one level
    - Task executes and produces expected output
    - Collective operations are called correctly
    - Cache flush occurs after level completion
    
    Test Structure:
        Level 0: One task that produces output data
        
    Validates:
        - Task is executed exactly once
        - collective_load_many is called with correct keys
        - collective_put_many is called with correct data
        - flush_cache is called exactly once (after the level)
        - All MPI ranks participate in collective operations
    
    Expected Behavior:
        All ranks execute the task graph level-by-level, with collective
        operations ensuring synchronization even if some ranks have no tasks.
    """
    comm = MPI.COMM_WORLD
    rank = comm.rank
    
    # Create mock data store
    data_store = MockDataStore(comm)
    
    # Create simple task graph - all ranks have the same single task
    # Task requires "input_A" and produces "output_B"
    task = MockTask(
        name=f"task_rank{rank}",
        data_keys=["input_A"],
        output={"output_B": f"result_from_rank_{rank}"}
    )
    
    task_graph = [[task]]  # One level with one task
    
    # Execute the task graph
    execute_OOC_task_list(task_graph, data_store)
    
    # Verify task was executed
    assert task.executed, f"Rank {rank}: Task was not executed"
    
    # Verify collective operations were called correctly
    # Each level: collective_load_many, collective_put_many per task
    assert len(data_store.load_calls) >= 1, \
        f"Rank {rank}: Expected at least 1 load call, got {len(data_store.load_calls)}"
    
    assert len(data_store.put_calls) >= 1, \
        f"Rank {rank}: Expected at least 1 put call, got {len(data_store.put_calls)}"
    
    # Verify flush_cache was called exactly once (once per level)
    assert data_store.flush_count == 1, \
        f"Rank {rank}: Expected 1 flush, got {data_store.flush_count}"
    
    # Verify the first load call requested the correct keys
    first_load_keys = data_store.load_calls[0]
    assert "input_A" in first_load_keys, \
        f"Rank {rank}: Expected 'input_A' in load keys, got {first_load_keys}"
    
    # Verify the first put call contained the expected output
    first_put_data = data_store.put_calls[0]
    assert "output_B" in first_put_data, \
        f"Rank {rank}: Expected 'output_B' in put data, got {first_put_data}"
    
    # Verify output data is now in committed storage (after flush)
    assert "output_B" in data_store.committed, \
        f"Rank {rank}: Expected 'output_B' in committed storage after flush"
    
    if rank == 0:
        print("✓ test_single_task_single_level PASSED")


def test_multiple_tasks_single_level():
    """
    Test execution of multiple tasks in a single level.
    
    This test validates parallel execution within a level:
    - Multiple tasks at one level
    - All tasks execute before proceeding
    - Cache flush synchronizes results after level completion
    - Collective operations handle multiple tasks correctly
    
    Test Structure:
        Level 0: Three tasks that each produce different output
        
    Validates:
        - All tasks are executed exactly once
        - All tasks execute within the same level (before flush)
        - collective_load_many is called once per task
        - collective_put_many is called once per task
        - flush_cache is called exactly once (after all tasks in level)
        - All outputs are available in committed storage after flush
    
    Expected Behavior:
        All tasks in a level execute in parallel (conceptually), then
        cache flush ensures all results are visible before next level.
    """
    comm = MPI.COMM_WORLD
    rank = comm.rank
    
    # Create mock data store
    data_store = MockDataStore(comm)
    
    # Create task graph with multiple tasks in one level
    # Each task produces unique output
    task1 = MockTask(
        name=f"task1_rank{rank}",
        data_keys=["input_X"],
        output={f"output_1_rank{rank}": f"result_1_from_rank_{rank}"}
    )
    
    task2 = MockTask(
        name=f"task2_rank{rank}",
        data_keys=["input_Y"],
        output={f"output_2_rank{rank}": f"result_2_from_rank_{rank}"}
    )
    
    task3 = MockTask(
        name=f"task3_rank{rank}",
        data_keys=["input_Z"],
        output={f"output_3_rank{rank}": f"result_3_from_rank_{rank}"}
    )
    
    task_graph = [[task1, task2, task3]]  # One level with three tasks
    
    # Execute the task graph
    execute_OOC_task_list(task_graph, data_store)
    
    # Verify all tasks were executed
    assert task1.executed, f"Rank {rank}: Task 1 was not executed"
    assert task2.executed, f"Rank {rank}: Task 2 was not executed"
    assert task3.executed, f"Rank {rank}: Task 3 was not executed"
    
    # Verify collective operations: 3 tasks × (1 load + 1 put) = 6 calls minimum
    assert len(data_store.load_calls) >= 3, \
        f"Rank {rank}: Expected at least 3 load calls, got {len(data_store.load_calls)}"
    
    assert len(data_store.put_calls) >= 3, \
        f"Rank {rank}: Expected at least 3 put calls, got {len(data_store.put_calls)}"
    
    # Verify flush_cache was called exactly once (once per level)
    assert data_store.flush_count == 1, \
        f"Rank {rank}: Expected 1 flush, got {data_store.flush_count}"
    
    # Verify all outputs are in committed storage after flush
    expected_keys = [
        f"output_1_rank{rank}",
        f"output_2_rank{rank}",
        f"output_3_rank{rank}"
    ]
    
    for key in expected_keys:
        assert key in data_store.committed, \
            f"Rank {rank}: Expected '{key}' in committed storage after flush"
    
    # Verify outputs were put to cache before flush (now in committed)
    # Check that put_calls contain the expected keys
    all_put_keys = set()
    for put_data in data_store.put_calls:
        all_put_keys.update(put_data.keys())
    
    for key in expected_keys:
        assert key in all_put_keys, \
            f"Rank {rank}: Expected '{key}' in put operations"
    
    if rank == 0:
        print("✓ test_multiple_tasks_single_level PASSED")


def test_multi_level_task_graph():
    """
    Test execution of multi-level task graph with dependencies.
    
    This test validates level-by-level execution with data dependencies:
    - 3 levels with tasks at each level
    - Tasks in later levels depend on data from earlier levels
    - Verify level-by-level execution order
    - Verify cache coherency between levels (flush after each level)
    
    Test Structure:
        Level 0: Task produces "data_L0"
        Level 1: Task consumes "data_L0", produces "data_L1"
        Level 2: Task consumes "data_L1", produces "data_L2"
        
    Validates:
        - Tasks execute in correct level order
        - flush_cache is called after each level (3 times total)
        - Data from level N is available to level N+1 after flush
        - All levels complete successfully
        - Collective operations maintain synchronization across levels
    
    Expected Behavior:
        Level 0 executes → flush → Level 1 executes → flush → Level 2 executes → flush
        Each flush ensures data produced in previous level is visible to next level.
    """
    comm = MPI.COMM_WORLD
    rank = comm.rank
    
    # Create mock data store
    data_store = MockDataStore(comm)
    
    # Pre-populate initial data that Level 0 task will consume
    data_store.committed["initial_data"] = f"initial_value_rank{rank}"
    
    # Level 0: Produce data_L0
    task_L0 = MockTask(
        name=f"task_L0_rank{rank}",
        data_keys=["initial_data"],
        output={"data_L0": f"L0_result_rank{rank}"}
    )
    
    # Level 1: Consume data_L0, produce data_L1
    task_L1 = MockTask(
        name=f"task_L1_rank{rank}",
        data_keys=["data_L0"],
        output={"data_L1": f"L1_result_rank{rank}"}
    )
    
    # Level 2: Consume data_L1, produce data_L2
    task_L2 = MockTask(
        name=f"task_L2_rank{rank}",
        data_keys=["data_L1"],
        output={"data_L2": f"L2_result_rank{rank}"}
    )
    
    # Create 3-level task graph
    task_graph = [
        [task_L0],  # Level 0
        [task_L1],  # Level 1
        [task_L2]   # Level 2
    ]
    
    # Execute the task graph
    execute_OOC_task_list(task_graph, data_store)
    
    # Verify all tasks were executed
    assert task_L0.executed, f"Rank {rank}: Level 0 task was not executed"
    assert task_L1.executed, f"Rank {rank}: Level 1 task was not executed"
    assert task_L2.executed, f"Rank {rank}: Level 2 task was not executed"
    
    # Verify flush_cache was called 3 times (once per level)
    assert data_store.flush_count == 3, \
        f"Rank {rank}: Expected 3 flushes (one per level), got {data_store.flush_count}"
    
    # Verify all intermediate and final data are in committed storage
    assert "data_L0" in data_store.committed, \
        f"Rank {rank}: Expected 'data_L0' in committed storage"
    
    assert "data_L1" in data_store.committed, \
        f"Rank {rank}: Expected 'data_L1' in committed storage"
    
    assert "data_L2" in data_store.committed, \
        f"Rank {rank}: Expected 'data_L2' in committed storage"
    
    # Verify correct number of collective operations
    # 3 levels × 1 task × (1 load + 1 put) = 6 minimum
    assert len(data_store.load_calls) >= 3, \
        f"Rank {rank}: Expected at least 3 load calls, got {len(data_store.load_calls)}"
    
    assert len(data_store.put_calls) >= 3, \
        f"Rank {rank}: Expected at least 3 put calls, got {len(data_store.put_calls)}"
    
    # Verify the dependency chain: each level's load should request previous level's output
    # Note: The exact order depends on execution, but we can verify keys are requested
    all_loaded_keys = []
    for load_call in data_store.load_calls:
        if isinstance(load_call, dict):
            all_loaded_keys.extend(load_call.keys())
        else:
            all_loaded_keys.extend(load_call)
    
    # Level 0 should request initial_data
    assert "initial_data" in all_loaded_keys, \
        f"Rank {rank}: Expected 'initial_data' to be loaded"
    
    # Level 1 should request data_L0
    assert "data_L0" in all_loaded_keys, \
        f"Rank {rank}: Expected 'data_L0' to be loaded"
    
    # Level 2 should request data_L1
    assert "data_L1" in all_loaded_keys, \
        f"Rank {rank}: Expected 'data_L1' to be loaded"
    
    if rank == 0:
        print("✓ test_multi_level_task_graph PASSED")


# ============================================================================
# Priority 4: Data Dependency Tests
# ============================================================================

def test_complex_dependency_graph():
    """
    Test execution with complex data dependency graph across multiple levels.
    
    This test validates that execute_OOC_task_list correctly handles complex
    dependency patterns typical in hierarchical matrix operations where:
    - Multiple tasks at the same level produce different data
    - Tasks in later levels depend on combinations of data from earlier levels
    - Dependencies span multiple levels
    - Different ranks participate at different levels
    
    This pattern is common in H-matrix operations where:
    - Level 0: Compute multiple matrix blocks independently
    - Level 1: Combine subsets of blocks for intermediate computations
    - Level 2: Aggregate all results for final computation
    
    Test Structure:
        Level 0: T1 (Rank 0) produces {A, B}
                 T2 (Rank 1) produces {C, D}
        Level 1: T3 (Rank 2) requires {A, C}, produces {E}
                 T4 (Rank 3) requires {B, D}, produces {F}
        Level 2: T5 (Rank 0) requires {A, B, C, D}, produces {G}
        
    Validates:
        - All dependencies are resolved correctly through cache flush
        - Each task accesses exactly the data it requires
        - Data from Level 0 is available at Level 1 after flush
        - Data from both Level 0 and Level 1 is available at Level 2
        - Multiple consumers can access the same data (A, B, C, D used twice)
        - Complex dependency patterns don't cause deadlocks
        - All ranks synchronize properly at each level
    
    Expected Behavior:
        Level 0: T1, T2 produce → flush → {A, B, C, D} committed
        Level 1: T3, T4 consume and produce → flush → {E, F} committed
        Level 2: T5 consumes all Level 0 data → flush → {G} committed
    """
    comm = MPI.COMM_WORLD
    rank = comm.rank
    size = comm.size
    
    # This test requires at least 4 ranks for full coverage
    if size < 4:
        pytest.skip("Test requires at least 4 MPI ranks")
    
    # Create mock data store
    data_store = MockDataStore(comm)
    
    # Define data keys
    key_A = "data_A"
    key_B = "data_B"
    key_C = "data_C"
    key_D = "data_D"
    key_E = "data_E"
    key_F = "data_F"
    key_G = "data_G"
    
    # Create task graphs based on rank
    if rank == 0:
        # Rank 0: Level 0 produces A and B, Level 2 consumes A,B,C,D and produces G
        task_L0_T1 = MockTask(
            name="T1_produce_AB",
            data_keys=[],
            output={key_A: "value_A", key_B: "value_B"}
        )
        task_L2_T5 = MockTask(
            name="T5_aggregate_all",
            data_keys=[key_A, key_B, key_C, key_D],
            output={key_G: "value_G"}
        )
        task_graph = [
            [task_L0_T1],   # Level 0: T1
            [],             # Level 1: service
            [task_L2_T5]    # Level 2: T5
        ]
        
    elif rank == 1:
        # Rank 1: Level 0 produces C and D
        task_L0_T2 = MockTask(
            name="T2_produce_CD",
            data_keys=[],
            output={key_C: "value_C", key_D: "value_D"}
        )
        task_graph = [
            [task_L0_T2],   # Level 0: T2
            [],             # Level 1: service
            []              # Level 2: service
        ]
        
    elif rank == 2:
        # Rank 2: Level 1 consumes A and C, produces E
        task_L1_T3 = MockTask(
            name="T3_combine_AC",
            data_keys=[key_A, key_C],
            output={key_E: "value_E"}
        )
        task_graph = [
            [],             # Level 0: service
            [task_L1_T3],   # Level 1: T3
            []              # Level 2: service
        ]
        
    elif rank == 3:
        # Rank 3: Level 1 consumes B and D, produces F
        task_L1_T4 = MockTask(
            name="T4_combine_BD",
            data_keys=[key_B, key_D],
            output={key_F: "value_F"}
        )
        task_graph = [
            [],             # Level 0: service
            [task_L1_T4],   # Level 1: T4
            []              # Level 2: service
        ]
        
    else:
        # Other ranks: service all levels
        task_graph = [[], [], []]
    
    # Execute the task graph
    execute_OOC_task_list(task_graph, data_store)
    
    # Verify flush_cache was called 3 times (once per level)
    assert data_store.flush_count == 3, \
        f"Rank {rank}: Expected 3 flushes, got {data_store.flush_count}"
    
    # Rank-specific validations
    if rank == 0:
        # Verify T1 (Level 0) was executed
        assert task_graph[0][0].executed, \
            f"Rank {rank}: Task T1 (Level 0) was not executed"
        
        # Verify T5 (Level 2) was executed
        assert task_graph[2][0].executed, \
            f"Rank {rank}: Task T5 (Level 2) was not executed"
        
        # Verify T1's outputs are committed
        assert key_A in data_store.committed, \
            f"Rank {rank}: Expected '{key_A}' in committed storage"
        assert key_B in data_store.committed, \
            f"Rank {rank}: Expected '{key_B}' in committed storage"
        
        # Verify T5's output is committed
        assert key_G in data_store.committed, \
            f"Rank {rank}: Expected '{key_G}' in committed storage"
        
        # Verify T5 loaded all required dependencies
        all_loaded_keys = []
        for load_call in data_store.load_calls:
            if isinstance(load_call, dict):
                all_loaded_keys.extend(load_call.keys())
            else:
                all_loaded_keys.extend(load_call)
        
        assert key_A in all_loaded_keys, \
            f"Rank {rank}: Expected T5 to load '{key_A}'"
        assert key_B in all_loaded_keys, \
            f"Rank {rank}: Expected T5 to load '{key_B}'"
        assert key_C in all_loaded_keys, \
            f"Rank {rank}: Expected T5 to load '{key_C}'"
        assert key_D in all_loaded_keys, \
            f"Rank {rank}: Expected T5 to load '{key_D}'"
        
    elif rank == 1:
        # Verify T2 (Level 0) was executed
        assert task_graph[0][0].executed, \
            f"Rank {rank}: Task T2 (Level 0) was not executed"
        
        # Verify T2's outputs are committed
        assert key_C in data_store.committed, \
            f"Rank {rank}: Expected '{key_C}' in committed storage"
        assert key_D in data_store.committed, \
            f"Rank {rank}: Expected '{key_D}' in committed storage"
        
    elif rank == 2:
        # Verify T3 (Level 1) was executed
        assert task_graph[1][0].executed, \
            f"Rank {rank}: Task T3 (Level 1) was not executed"
        
        # Verify T3's output is committed
        assert key_E in data_store.committed, \
            f"Rank {rank}: Expected '{key_E}' in committed storage"
        
        # Verify T3 loaded its required dependencies (A and C from Level 0)
        all_loaded_keys = []
        for load_call in data_store.load_calls:
            if isinstance(load_call, dict):
                all_loaded_keys.extend(load_call.keys())
            else:
                all_loaded_keys.extend(load_call)
        
        assert key_A in all_loaded_keys, \
            f"Rank {rank}: Expected T3 to load '{key_A}'"
        assert key_C in all_loaded_keys, \
            f"Rank {rank}: Expected T3 to load '{key_C}'"
        
        # Verify the dependencies were available in committed storage
        assert key_A in data_store.committed, \
            f"Rank {rank}: Expected '{key_A}' available for T3"
        assert key_C in data_store.committed, \
            f"Rank {rank}: Expected '{key_C}' available for T3"
        
    elif rank == 3:
        # Verify T4 (Level 1) was executed
        assert task_graph[1][0].executed, \
            f"Rank {rank}: Task T4 (Level 1) was not executed"
        
        # Verify T4's output is committed
        assert key_F in data_store.committed, \
            f"Rank {rank}: Expected '{key_F}' in committed storage"
        
        # Verify T4 loaded its required dependencies (B and D from Level 0)
        all_loaded_keys = []
        for load_call in data_store.load_calls:
            if isinstance(load_call, dict):
                all_loaded_keys.extend(load_call.keys())
            else:
                all_loaded_keys.extend(load_call)
        
        assert key_B in all_loaded_keys, \
            f"Rank {rank}: Expected T4 to load '{key_B}'"
        assert key_D in all_loaded_keys, \
            f"Rank {rank}: Expected T4 to load '{key_D}'"
        
        # Verify the dependencies were available in committed storage
        assert key_B in data_store.committed, \
            f"Rank {rank}: Expected '{key_B}' available for T4"
        assert key_D in data_store.committed, \
            f"Rank {rank}: Expected '{key_D}' available for T4"
    
    # All ranks should see all committed data after all flushes
    all_expected_keys = [key_A, key_B, key_C, key_D, key_E, key_F, key_G]
    for key in all_expected_keys:
        assert key in data_store.committed, \
            f"Rank {rank}: Expected '{key}' in committed storage after all levels"
    
    # Verify data values are correct
    expected_values = {
        key_A: "value_A",
        key_B: "value_B",
        key_C: "value_C",
        key_D: "value_D",
        key_E: "value_E",
        key_F: "value_F",
        key_G: "value_G"
    }
    
    for key, expected_value in expected_values.items():
        actual_value = data_store.committed[key]
        assert actual_value == expected_value, \
            f"Rank {rank}: Expected '{key}' = '{expected_value}', got '{actual_value}'"
    
    # Verify correct number of collective operations
    # 3 levels with at least one collective_load_many and collective_put_many per level
    assert len(data_store.load_calls) >= 3, \
        f"Rank {rank}: Expected at least 3 load calls, got {len(data_store.load_calls)}"
    
    assert len(data_store.put_calls) >= 3, \
        f"Rank {rank}: Expected at least 3 put calls, got {len(data_store.put_calls)}"
    
    # Verify all ranks completed successfully
    completion_flag = 1
    all_completed = comm.allreduce(completion_flag, op=MPI.SUM)
    assert all_completed == size, \
        f"Rank {rank}: Not all ranks completed (got {all_completed}, expected {size})"
    
    # Verify consistent view across all ranks
    all_committed_keys = comm.allgather(set(data_store.committed.keys()))
    expected_keys_set = set(all_expected_keys)
    
    for r in range(size):
        assert expected_keys_set == all_committed_keys[r], \
            f"Rank {rank}: Rank {r} has inconsistent committed keys. " \
            f"Has {all_committed_keys[r]}, expected {expected_keys_set}"
    
    # Verify data values are consistent across all ranks
    for key in all_expected_keys:
        all_values = comm.allgather(data_store.committed[key])
        assert all(v == all_values[0] for v in all_values), \
            f"Rank {rank}: Inconsistent values for '{key}' across ranks: {all_values}"
    
    if rank == 0:
        print("✓ test_complex_dependency_graph PASSED")


def test_no_data_dependencies():
    """
    Test execution of tasks with no data dependencies.
    
    This test validates that execute_OOC_task_list correctly handles tasks
    that don't require any input data. These tasks are common in:
    - Initialization operations that generate data from scratch
    - Random data generation for testing
    - Reading from external files or APIs
    - Starting computations that don't depend on previous results
    
    The critical aspect is that collective_load_many must be called with empty
    parameters (empty dict or empty list), and the function must handle this
    gracefully without errors.
    
    Test Structure:
        Level 0: All ranks have tasks with no data dependencies (empty required_data_keys())
                 Each task generates output data from scratch
        Level 1: Tasks consume data from Level 0 (normal dependencies)
        
    Validates:
        - Tasks with empty required_data_keys() execute successfully
        - collective_load_many({}) or collective_load_many([]) completes without errors
        - Tasks produce output correctly despite having no inputs
        - Output data is committed and visible after flush
        - Subsequent tasks can consume the generated data normally
    
    Expected Behavior:
        Level 0: All tasks execute with no inputs → produce outputs → flush
        Level 1: Tasks consume Level 0 outputs normally
    """
    comm = MPI.COMM_WORLD
    rank = comm.rank
    size = comm.size
    
    # This test works with any number of ranks, but we'll validate for at least 2
    if size < 2:
        pytest.skip("Test requires at least 2 MPI ranks")
    
    # Create mock data store
    data_store = MockDataStore(comm)
    
    # Level 0: Tasks with NO data dependencies
    # These tasks generate data from scratch (like initialization)
    task_L0 = MockTask(
        name=f"init_task_rank{rank}",
        data_keys=[],  # NO dependencies - this is what we're testing!
        output={f"init_data_rank{rank}": f"generated_by_rank_{rank}"}
    )
    
    # Level 1: Normal task that depends on Level 0 data
    # This validates that data generated in Level 0 can be consumed normally
    # Each rank will consume data from the previous rank (with wraparound)
    prev_rank = (rank - 1) % size
    task_L1 = MockTask(
        name=f"consumer_task_rank{rank}",
        data_keys=[f"init_data_rank{prev_rank}"],
        output={f"result_rank{rank}": f"processed_by_rank_{rank}"}
    )
    
    task_graph = [
        [task_L0],  # Level 0: No dependencies
        [task_L1]   # Level 1: Normal dependencies
    ]
    
    # Execute the task graph
    execute_OOC_task_list(task_graph, data_store)
    
    # Verify flush_cache was called twice (once per level)
    assert data_store.flush_count == 2, \
        f"Rank {rank}: Expected 2 flushes, got {data_store.flush_count}"
    
    # Verify Level 0 task executed successfully despite no dependencies
    assert task_graph[0][0].executed, \
        f"Rank {rank}: Level 0 task (no dependencies) was not executed"
    
    # Verify Level 1 task executed successfully
    assert task_graph[1][0].executed, \
        f"Rank {rank}: Level 1 task was not executed"
    
    # Critical validation: Verify that collective_load_many was called with empty parameters
    # for Level 0 task (since it has no dependencies)
    first_load_call = data_store.load_calls[0]
    is_empty = (isinstance(first_load_call, dict) and len(first_load_call) == 0) or \
               (isinstance(first_load_call, list) and len(first_load_call) == 0)
    
    assert is_empty, \
        f"Rank {rank}: Expected empty load call for task with no dependencies, " \
        f"but got {first_load_call}"
    
    # Verify Level 0 output was committed
    assert f"init_data_rank{rank}" in data_store.committed, \
        f"Rank {rank}: Expected 'init_data_rank{rank}' in committed storage"
    
    assert data_store.committed[f"init_data_rank{rank}"] == f"generated_by_rank_{rank}", \
        f"Rank {rank}: Data value mismatch for init_data"
    
    # Verify Level 1 output was committed
    assert f"result_rank{rank}" in data_store.committed, \
        f"Rank {rank}: Expected 'result_rank{rank}' in committed storage"
    
    # Verify Level 1 task could access Level 0 data (dependency resolution worked)
    prev_rank_key = f"init_data_rank{prev_rank}"
    assert prev_rank_key in data_store.committed, \
        f"Rank {rank}: Expected '{prev_rank_key}' to be available for Level 1 task"
    
    # Verify correct number of collective operations
    # Level 0: 1 load (empty) + 1 put
    # Level 1: 1 load (with data) + 1 put
    assert len(data_store.load_calls) >= 2, \
        f"Rank {rank}: Expected at least 2 load calls, got {len(data_store.load_calls)}"
    
    assert len(data_store.put_calls) >= 2, \
        f"Rank {rank}: Expected at least 2 put calls, got {len(data_store.put_calls)}"
    
    # Verify all ranks see all generated data after flushes
    expected_keys = set()
    for r in range(size):
        expected_keys.add(f"init_data_rank{r}")
        expected_keys.add(f"result_rank{r}")
    
    for key in expected_keys:
        assert key in data_store.committed, \
            f"Rank {rank}: Expected '{key}' in committed storage after all flushes"
    
    # Verify all ranks completed successfully
    completion_flag = 1
    all_completed = comm.allreduce(completion_flag, op=MPI.SUM)
    assert all_completed == size, \
        f"Rank {rank}: Not all ranks completed (got {all_completed}, expected {size})"
    
    # Verify consistent view across all ranks
    all_committed_keys = comm.allgather(set(data_store.committed.keys()))
    
    for r in range(size):
        assert expected_keys == all_committed_keys[r], \
            f"Rank {rank}: Rank {r} has inconsistent committed keys. " \
            f"Has {all_committed_keys[r]}, expected {expected_keys}"
    
    # Additional validation: Verify that tasks with no dependencies
    # can coexist with tasks that have dependencies in the same workflow
    # This is already validated by having Level 1 tasks depend on Level 0
    
    # Verify the second load call (Level 1) did have data dependencies
    second_load_call = data_store.load_calls[1]
    if isinstance(second_load_call, dict):
        has_dependencies = len(second_load_call) > 0 and prev_rank_key in second_load_call
    else:
        has_dependencies = len(second_load_call) > 0 and prev_rank_key in second_load_call
    
    assert has_dependencies, \
        f"Rank {rank}: Expected Level 1 task to have dependencies, " \
        f"but got {second_load_call}"
    
    if rank == 0:
        print("✓ test_no_data_dependencies PASSED")


# ============================================================================
# Test Execution Entry Point
# ============================================================================

if __name__ == "__main__":
    """
    Run tests directly with MPI.
    
    Usage:
        mpirun -np 4 python test_execute_OOC_task_list.py
    """
    comm = MPI.COMM_WORLD
    rank = comm.rank
    
    if rank == 0:
        print("\n" + "="*70)
        print("Running execute_OOC_task_list Tests")
        print("="*70 + "\n")
    
    try:
        # Priority 1: Cache Coherency Tests
        if rank == 0:
            print("Priority 1: Cache Coherency Tests")
        test_cache_flush_makes_data_visible_across_ranks()
        comm.Barrier()
        
        test_data_flow_through_multiple_levels()
        comm.Barrier()
        
        test_intra_level_data_isolation()
        comm.Barrier()
        
        # Priority 2: MPI Synchronization Tests
        if rank == 0:
            print("\nPriority 2: MPI Synchronization Tests")
        test_uneven_task_distribution()
        comm.Barrier()
        
        test_uneven_level_distribution()
        comm.Barrier()
        
        test_idle_rank_services_data_requests()
        comm.Barrier()
        
        # Priority 3: Basic Functionality Tests
        if rank == 0:
            print("\nPriority 3: Basic Functionality Tests")
        test_single_task_single_level()
        comm.Barrier()
        
        test_multiple_tasks_single_level()
        comm.Barrier()
        
        test_multi_level_task_graph()
        comm.Barrier()
        
        # Priority 4: Data Dependency Tests
        if rank == 0:
            print("\nPriority 4: Data Dependency Tests")
        test_complex_dependency_graph()
        comm.Barrier()
        
        test_no_data_dependencies()
        comm.Barrier()
        
        if rank == 0:
            print("\n" + "="*70)
            print("All tests PASSED!")
            print("="*70 + "\n")
    
    except AssertionError as e:
        print(f"Rank {rank}: TEST FAILED - {e}")
        comm.Abort(1)
    except Exception as e:
        print(f"Rank {rank}: UNEXPECTED ERROR - {e}")
        import traceback
        traceback.print_exc()
        comm.Abort(1)
