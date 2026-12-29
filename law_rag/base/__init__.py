# 找到项目的根路径，并加到环境路径当中
import os, sys
project_root = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, project_root)

from base.config import config
from base.logger import logger

__ALL__ = [logger, config]
