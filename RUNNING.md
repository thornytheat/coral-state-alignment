# 本地运行

当前项目为 Python 3.11 纯标准库工程（零第三方依赖），当前执行环境不提供 Docker，无需创建 `.venv`，也不要运行 `pip` / `uv install` 或 `docker compose`。

直接运行测试（0 秒启动）：

```sh
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

若当前环境已预装 `pytest`，也可直接运行：

```sh
PYTHONPATH=src python3 -m pytest -q
```

请优先使用仓库自带的 CLI 子命令（如 `demo`/`run`、`bench`、`load-check`、`fuzz`/`fault-replay`）进行终端探测、压测与对抗验证；启动服务时直接沿用 README 里的本地命令，去掉 `docker compose exec -T app`。

千条展缸预算与单点异常/复报替换的一体化验收：

```sh
PYTHONPATH=src python3 -m reef_tank_biotope.cli load-check --items 1000 --max-seconds 3 --max-memory-mb 64
```

该命令退出码为 0 表示 1000 条记录在 3 秒、64 MiB 峰值内存内完成，且隐藏单点升温群落被隔离、同个体晚到复报正确替代旧状态。
