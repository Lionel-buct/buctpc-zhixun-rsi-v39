# Harness

后续代码放在这里，负责读取历史、选择实验、调用训练工具、验证指标、接受或回滚，并写入 SwanLab。

预期模块：

- `main.py`：主循环和运行入口
- `planner.py`：MockPlanner 和 PyTRiO Planner
- `tools.py`：受控的训练、验证和预测工具
- `history.py`：历史记录读取和写入
