
import mpi4py

def execute_OOC_task_list( task_graph, data_store ):
	"""
	Execute tasks while servicing distriubted data requests.
	
	Arguments:
		task_graph : list of lists of task objects
			This is expected to be unique to each process.
			A cache_flush is called after each list of tasks is executed.
		data_store : DataStore object
			Distributed data server type object to interface with the tasks.
	"""
	n_lvls = data_store.comm.allreduce( len(task_graph), mpi4py.MPI.MAX )
	
	for level in task_graph:
		n_tasks = data_store.comm.allreduce( len(level), mpi4py.MPI.MAX )
		
		for task in level:
			# get all operands
			data_needs = task.required_data_keys()
			data_store.collective_load_many( data_needs )
			
			# do operation
			data_to_put = task( data_store )
			
			# put modified operands
			data_store.collective_put_many( data_to_put )
		
		for _ in range(len(my_tasks),n_tasks):
			# help get and put all operands
			data_store.collective_load_many( {} )
			data_store.collective_put_many( {} )

		data_store.flush_cache()
	
	# Service remaining levels on other processes
	for _ in range(len(task_graph),n_lvls):
		n_tasks = data_store.comm.allreduce( 0, mpi4py.MPI.MAX )
		
		for _ in range(n_tasks):
			# help get and put all operands
			data_store.collective_load_many( {} )
			data_store.collective_put_many( {} )

		data_store.flush_cache()
		
