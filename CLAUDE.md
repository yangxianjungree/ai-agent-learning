# 仓库规则：AI Agent 学习

本仓库用于学习 AI Agent 开发，包含多个**相互隔离**的课程（courses）和实验 demo（demos）。

**最高原则：每个课程 / demo 必须完全自包含于自己的子目录内，项目之间互不依赖、互不影响。**

## 目录布局

```
ai-agent-learning/
├── CLAUDE.md          # 本文件：全局规则（作用于所有子目录）
├── README.md          # 总索引：所有课程 / demo 的登记表
├── .gitignore
├── courses/           # 系统性课程，按编号归档
│   └── 01-agent-loop/
├── demos/             # 独立实验 / 测试 demo
│   └── tool-calling-weather/
├── playground/        # 临时草稿区，可随意丢弃（不提交 git）
└── shared/            # 经用户批准后才可放入的显式共享代码
```

## 隔离规则（必须遵守）

1. **自包含**：每个 `courses/<name>/`、`demos/<name>/` 都是独立项目，必须包含：
   - `README.md`：目标、运行方式、依赖安装、环境变量、使用端口、所用模型/供应商
   - 依赖清单：Python → `pyproject.toml`（uv）或 `requirements.txt`；Node → `package.json` + lockfile
   - `.env.example`：列出所需环境变量（只含变量名与占位值）
2. **禁止跨目录引用**：项目之间不得 import / require 彼此的代码。需要复用就复制；确需共享时先征得用户同意，再放入 `shared/`。
3. **依赖独立**：每个项目自行安装依赖；不共享 `node_modules`、`.venv`、`venv`。
4. **不越界修改**：在某项目目录内工作时，不修改其他项目、`shared/` 或根目录文件，除非用户明确要求。
5. **端口不冲突**：web demo 在项目 README 和根索引中登记端口，新建时避开已登记端口。
6. **单一仓库**：整个学习仓库共用一个 git；子目录内不再单独 `git init`。

## 命名规范

- 课程：`courses/<NN>-<kebab-case>`（NN 为两位编号，按学习顺序），例：`courses/01-agent-loop`
- Demo：`demos/<kebab-case>`，例：`demos/rag-basics`
- 目录名用英文 kebab-case；README 与注释可用中文。
- 每个子项目可自带 `CLAUDE.md` 写项目级特殊说明；在该目录内工作时以项目级规则为准（更靠近文件的规则优先）。

## 新建课程 / demo 的流程（Claude 执行）

当用户要求"新建一个课程 / demo / 实验"时：

1. 在 `courses/` 或 `demos/` 下创建符合命名规范的子目录；
2. 生成自包含脚手架：`README.md`、依赖清单、`.env.example`（Python 默认 uv，Node 默认 pnpm；用户另有偏好则从其偏好）；
3. 在根 `README.md` 的索引表中登记（目录、主题、端口、状态）；
4. 不要顺手修改任何其他项目。

## 临时试验

- 探索性、临时性的代码放 `playground/`，可不遵守脚手架要求、不提交 git；
- 试验成熟后，按正式规范迁移到 `demos/` 并在索引中登记。

## 密钥安全

- API key 只写入各项目的 `.env`（已被 `.gitignore` 忽略）；
- 提交的只有 `.env.example`；
- 不在代码、README、日志或说明中硬编码、粘贴密钥。

## 模型与供应商

- 每个项目在 README 中记录所用模型与供应商；
- 不假设所有项目共用同一供应商 / 模型，不在项目间硬编码共享模型配置。
