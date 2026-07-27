ITMPRec 原型系统

本项目是基于 T-PRA 框架改进的牵引式对话推荐系统原型。核心创新是提出弹性与塑性意图迁移的持久性分型机制，解决现有方法默认意图偏移单向累积的问题。

现有方法包括 T-PRA 和 ITMPRec 都假设用户意图一旦被牵引就会稳定保持，但真实场景中用户会出现两种不同模式：弹性偏移在牵引停止后意图回弹，塑性偏移则能稳定保持。系统在 intent.py 中记录意图轨迹 progress_trace，通过检测回弹模式将偏移分型为 elastic、plastic、unknown，弹性用户先巩固再推荐目标，塑性用户直接推荐。实验表明该机制将弹性用户的目标接受率从 26.00% 提升到 98.67%，过早兑现失败率从 23.67% 降到 0.33%，且对塑性用户无副作用。

所有新增模块独立开发，未修改 T-PRA 原代码。


目录说明

api
    llm_api.py      大模型接口封装，支持 DeepSeek API 和 Mock 降级
    prompts.py      提示词管理

core
    intent.py       意图引擎，含弹性塑性分型核心逻辑
    agent_itmprec.py    主 Agent，ReAct 推理循环
    actions.py      动作解析与执行，支持 recommend、ask、clarify、explain
    rewards.py      多目标奖励函数
    ipg.py          牵引式候选重排
    memory.py       三层记忆管理
    config.py       配置中心

data
    convert_movielens.py    MovieLens 100K 数据转换脚本

env
    env_movielens.py    MovieLens 环境实现
    env_dialogue.py     对话环境封装
    task_movielens.py   任务适配器

training
    run_itmprec.py      主入口，运行训练或评估
    trajectory.py       轨迹收集与 DPO 数据生成

tests
    test_smoke_run.py   冒烟测试，无需 API
    test_api_quick.py   API 连通测试
    test_deepseek_api.py    DeepSeek 专项测试
    test_itmprec.py     单元测试
    test_api_mock.py    Mock 接口测试

experiment_elasticity.py    弹性塑性对比实验，独立运行，无需 API 和数据集


运行方式

1. 环境准备
   conda create -n itmprec python=3.10
   conda activate itmprec
   pip install openai numpy -i https://mirrors.aliyun.com/pypi/simple/

2. 冒烟测试（推荐先跑这个，无需 API）
   python tests/test_smoke_run.py
   预期输出：对话流程打印，最后显示测试通过

3. 弹性塑性对比实验（验证创新点）
   python experiment_elasticity.py
   预期输出：四行对比数据，弹性用户接受率 baseline 26% 分型策略 98.67%

4. API 模式（需要 DeepSeek Key）
   set DEEPSEEK_API_KEY=你的_key
   python training/run_itmprec.py --task_end_index 10 --save_dir demo
   结果保存在 new_itmp/demo 目录

5. Mock 完整链路（无需 API，使用本地模拟）
   python training/run_itmprec.py --no_use_api --task_end_index 10 --save_dir mock


实验结果

意图持久性分型对比实验（300 组模拟用户）

弹性用户  baseline      目标接受率 26.00%  平均轮数 8.24  过早兑现失败率 23.67%
弹性用户  分型策略      目标接受率 98.67%  平均轮数 8.71  过早兑现失败率 0.33%
塑性用户  baseline      目标接受率 100.00% 平均轮数 6.78  过早兑现失败率 0.00%
塑性用户  分型策略      目标接受率 100.00% 平均轮数 6.78  过早兑现失败率 0.00%

关键结论：分型机制显著提升弹性用户的推荐成功率，对塑性用户无额外轮数负担。


注意事项

1. API Key 通过环境变量传入，不要硬编码到代码中
2. 首次使用需准备 MovieLens 100K 数据并运行 convert_movielens.py
3. 本项目为学术考核原型，核心创新是弹性塑性意图迁移分型机制
