# 设置日志记录器
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - (%(filename)s:%(funcName)s:%(lineno)d) \n%(message)s'
)
# 屏蔽特定库的日志输出
logging.getLogger('sentence_transformers').setLevel(logging.WARNING)
logging.getLogger('filelock').setLevel(logging.WARNING)
logging.getLogger('torch_max_mem.api').setLevel(logging.CRITICAL)

logger = logging.getLogger(__name__)
