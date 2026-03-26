import threading
import time

# 高文件I/O占用线程
def io_load():
    while True:
        with open("testfile.txt", "w") as f:
            for _ in range(10000):
                f.write("This is a test.\n")

# 启动高文件I/O占用线程
io_thread = threading.Thread(target=io_load)
io_thread.daemon = True
io_thread.start()

# 保持程序运行
input("Press Enter to exit, file operations will stop...")
