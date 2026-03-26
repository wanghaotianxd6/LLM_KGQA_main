

def load_prompt(file_path):
    """
    从文件读取提示词
    """
    with open(file_path, 'r') as f:
        return f.read()
