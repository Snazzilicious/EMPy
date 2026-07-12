
from mpi4py import MPI

def execute_OOC_task_list( task_graph, data_store ):
    """
    Execute tasks while servicing distributed data requests.
    
    This function orchestrates the execution of out-of-core (OOC) hierarchical 
    matrix operations in a distributed MPI environment. It processes tasks 
    level-by-level, ensuring all MPI ranks stay synchronized and participate 
    in collective data operations.
    
    Arguments:
        task_graph : list of lists of task objects
            This is expected to be unique to each process. Each sublist represents
            a level of tasks that can execute in parallel. Task dependencies are
            handled by the level structure (tasks in level N+1 may depend on results
            from level N).
            
        data_store : DataStore object
            Distributed data server type object to interface with the tasks.
            Provides collective_load_many(), collective_put_many(), and flush_cache()
            methods for distributed data management.
    
    Cache Coherency:
        The flush_cache() call after each level is CRITICAL for correctness in the
        distributed environment. It ensures that data modified by one process during
        the current level is properly committed/published before the next level begins.
        Without this flush, processes in subsequent levels may receive stale cached
        data instead of the updated values, leading to incorrect results.
        
        Example: If Rank 0 modifies matrix block A in level N, and Rank 1 needs to
        read A in level N+1, the flush_cache() between levels ensures Rank 1 sees
        the modifications made by Rank 0.
    
    Synchronization:
        All processes participate in collective operations at each level, even if they
        have no local tasks. This allows:
          - Idle processes to service data requests from active processes
          - Proper MPI synchronization across all ranks
          - Balanced participation in the distributed data store
    """
    n_lvls = data_store.comm.allreduce( len(task_graph), MPI.MAX )
    
    for level in task_graph:
        n_tasks = data_store.comm.allreduce( len(level), MPI.MAX )
        
        for task in level:
            # get all operands
            data_needs = task.required_data_keys()
            data_store.collective_load_many( data_needs )
            
            # do operation
            data_to_put = task( data_store )
            
            # put modified operands
            data_store.collective_put_many( data_to_put )
        
        for _ in range(len(level),n_tasks):
            # help get and put all operands
            data_store.collective_load_many( {} )
            data_store.collective_put_many( {} )

        data_store.flush_cache()
    
    # Service remaining levels on other processes
    for _ in range(len(task_graph),n_lvls):
        n_tasks = data_store.comm.allreduce( 0, MPI.MAX )
        
        for _ in range(n_tasks):
            # help get and put all operands
            data_store.collective_load_many( {} )
            data_store.collective_put_many( {} )

        data_store.flush_cache()
        
