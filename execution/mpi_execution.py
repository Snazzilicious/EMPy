
import mpi4py

def execute_OOC_task_list( task_graph, data_store ):
	
	for level in task_graph:
		my_tasks = [ task for task in level if task.executor_rank == my_rank ]
		
		n_tasks = data_store.comm.allreduce( len(my_tasks), mpi4py.MPI.MAX )
		
		for task in my_tasks:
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
