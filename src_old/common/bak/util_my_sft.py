import torch
import pynvml
import threading
import time
import random

# Define the global variable for memory allocation ratio
MEMORY_ALLOCATION_RATIO = 0.948

# Initialize NVML (NVIDIA Management Library)
pynvml.nvmlInit()

# Get the number of GPUs
device_count = pynvml.nvmlDeviceGetCount()

# Create a list to hold the dummy tensors
dummy_tensors = []


# Function to create a constant computation load on GPU
def constant_computation(device):
    while True:
        size = 1000
        a = torch.randn((size, size), device=f'cuda:{device}')
        b = torch.randn((size, size), device=f'cuda:{device}')
        for _ in range(1000):  # Increase the number of iterations to generate more load
            c = torch.matmul(a, b)
        del a, b, c  # Clean up tensors to free memory


# Function to allocate memory on GPUs
def allocate_memory():
    global dummy_tensors
    dummy_tensors = []

    for i in range(device_count):
        # Get the GPU handle
        handle = pynvml.nvmlDeviceGetHandleByIndex(i)

        # Get the total and available memory
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        total_memory = info.total
        free_memory = info.free

        # Allocate a percentage of available free memory
        memory_to_allocate = int(free_memory * MEMORY_ALLOCATION_RATIO)

        # Convert to bytes (PyTorch expects bytes)
        memory_to_allocate_in_bytes = memory_to_allocate

        # Allocate memory using a dummy tensor
        dummy_tensor = torch.empty((memory_to_allocate_in_bytes,), dtype=torch.int8, device=f'cuda:{i}')
        dummy_tensors.append(dummy_tensor)

        print(f"Allocated {memory_to_allocate_in_bytes / (1024 ** 2)} MB on GPU {i}.")


# Function to periodically check and reallocate memory
def periodic_memory_check():
    while True:
        time.sleep(10)
        allocate_memory()


# Initial memory allocation
allocate_memory()

# Start periodic memory check thread
memory_check_thread = threading.Thread(target=periodic_memory_check)
memory_check_thread.daemon = True
memory_check_thread.start()

# Start constant computation load threads
for i in range(device_count):
    computation_thread = threading.Thread(target=constant_computation, args=(i,))
    computation_thread.daemon = True
    computation_thread.start()

# Clean up NVML
pynvml.nvmlShutdown()

# Keep the program running
input("Press Enter to exit, allocated memory will be released upon exit...")
