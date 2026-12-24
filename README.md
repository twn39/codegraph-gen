<div align="center">

# codegraph-gen

**面向 AI Agent 的静态代码知识图谱与离线架构拓扑浏览器**

<p>
  <a href="https://pypi.org/project/codegraph-gen/"><img src="https://img.shields.io/pypi/v/codegraph-gen.svg?style=flat-square&color=2563eb" alt="PyPI Version"></a>
  <img src="https://img.shields.io/badge/python-3.11%2B-3776ab?style=flat-square" alt="Python 3.11+">
  <img src="https://img.shields.io/badge/languages-14-0ea5e9?style=flat-square" alt="14 Languages">
  <img src="https://img.shields.io/badge/code%20style-ruff-26b22f?style=flat-square" alt="Ruff">
  <img src="https://img.shields.io/badge/license-MIT-64748b?style=flat-square" alt="MIT License">
</p>

<p>
  <a href="https://bitsbyteslab.com">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://bitsbyteslab.com/badges/by-dark.svg" />
      <source media="(prefers-color-scheme: light)" srcset="https://bitsbyteslab.com/badges/by-light.svg" />
      <img alt="Built by bitsbyteslab" src="https://bitsbyteslab.com/badges/by-dark.svg" height="26" />
    </picture>
  </a>
</p>

<p>
  <a href="#快速开始">快速开始</a> &nbsp;·&nbsp;
  <a href="#核心能力">核心能力</a> &nbsp;·&nbsp;
  <a href="#支持语言">支持语言</a> &nbsp;·&nbsp;
  <a href="#cli-参考">CLI 参考</a> &nbsp;·&nbsp;
  <a href="#ai-agent-协同">AI Agent 协同</a> &nbsp;·&nbsp;
  <a href="#项目级配置">配置</a>
</p>

<br />

<img src="docs/assets/components-topology.png" alt="codegraph-gen Components Architecture Topology" width="100%" />

<sub><code>codegraph visualize .</code> 生成的零 CDN Retina HTML5 Canvas 交互式架构浏览器 · 支持 <b>Components</b> / <b>Files</b> / <b>Symbols</b> 三档视图与语义缩放</sub>

</div>

---

`codegraph-gen` 基于 `tree-sitter` 静态解析 14 种编程语言的源码，结合两阶段 Worklist 不动点类型推导、C3 MRO 继承链解析与 Louvain 社区发现，将代码库构建为**纯 Markdown 知识图谱（Obsidian-like Vault）**、机器可读的 `graph.json` 与**离线交互式拓扑浏览器**。

无需图数据库与外部大模型 API，Claude Code、Codex、Cursor、Antigravity 等 AI Agent 仅通过标准文件读取与相对链接跳转，即可低成本掌握全局架构、模块边界与双向调用链。

---

## 快速开始

```bash
# 1. 全局安装（推荐使用 uv）
uv tool install codegraph-gen

# 2. 在目标仓库根目录生成知识图谱（输出至 .codegraph/）
codegraph build .

# 3. 打开离线交互式架构浏览器
codegraph visualize .
```

> [!TIP]
> **一键接入 AI Agent 斜杠命令**：执行 `codegraph install --platform claude`（同时支持 `codex`、`cursor`、`antigravity`、`crush`、`gemini`、`windsurf`），之后在会话中输入 `/codegraph` 即可自动完成图谱重建与架构洞察回写。

<details>
<summary>作为当前虚拟环境依赖安装</summary>

```bash
uv pip install codegraph-gen
```

</details>

---

## 核心能力

- **两阶段语义解析引擎**：通过 `WorklistFixpointSolver`、预计算不可变 C3 MRO 与词法闭包回溯，跨文件解析 `calls`、`inherits`、`implements` 与 `imports` 关系。
- **自动模块聚类与架构诊断**：采用 Louvain 模块度聚类识别逻辑组件，自动输出高扇入/高扇出 **God Nodes**、文件级循环导入与符号级互调环路。
- **三档交互式 Canvas 浏览器**：零 CDN、完全离线可用。默认从 **Components** 概览出发（双击下钻），可无缝切换 **Files** 依赖图与 **Symbols** 语义缩放星图；悬停或点击节点实时点亮 1-hop 入边/出边，内置 `/` 实时搜索、测试节点过滤、表格视图与深浅主题。
- **面向大型仓库的增量构建**：纳秒级 Stat-First 缓存、多进程并行 AST 解析、零磁盘读增量 Markdown 渲染，并提供 `--strict` 与解析率阈值用于 CI 质量门禁。
- **离线 Agent 协同协议**：自动维护根目录 `AGENTS.md` 导航规则与 `.codegraph/AGENT_PROMPT.md` 分析模板，增量重建时自动保留已撰写的架构洞察。

```mermaid
flowchart LR
    A[Workspace] --> B[detect<br/>语言发现]
    B --> C[parser<br/>并行 AST 提取]
    C --> D[builder & resolver<br/>不动点推导 / C3 MRO]
    D --> E[cluster & analyzer<br/>Louvain 聚类 / 诊断]
    E --> F[Markdown Vault<br/>.codegraph/]
    E --> G[Canvas Topology<br/>graph.json / graph.html]
```

---

## 支持语言

现已原生支持 **14 种编程语言**（运行 `codegraph info` 可确认当前环境加载状态）：

| 领域 | 语言 | 文件扩展名 |
| :--- | :--- | :--- |
| **系统与底层** | C, C++, Rust, Go, Zig, Metal | `.c` `.h` `.cpp` `.cc` `.cxx` `.hpp` `.hxx` `.rs` `.go` `.zig` `.metal` |
| **应用与移动端** | Swift, Kotlin, Dart, C# | `.swift` `.kt` `.kts` `.dart` `.cs` |
| **Web 与脚本** | Python, JavaScript, TypeScript | `.py` `.js` `.mjs` `.cjs` `.ts` `.tsx` |
| **函数式** | OCaml | `.ml` `.mli` |

---

## CLI 参考

| 命令 | 用途 |
| :--- | :--- |
| `codegraph build .` | 增量扫描并构建 `.codegraph/` 知识图谱与 `graph.json` |
| `codegraph build . --no-cache` | 忽略本地缓存，强制执行完整全量构建 |
| `codegraph build . -e third_party/ -e docs/` | 追加排除目录（与默认规则及 `.codegraphrc` 累加生效） |
| `codegraph build . --strict --min-internal-resolve-rate 0.95` | 启用严格解析校验与 CI 内部符号解析率门禁 |
| `codegraph visualize .` / `codegraph vis .` | 生成离线 HTML5 Canvas 架构拓扑并在浏览器打开 |
| `codegraph install --platform <name>` | 为指定 AI Agent 注册 `/codegraph` 全局斜杠命令 |
| `codegraph info` | 查看工具版本及已注册的语言解析器列表 |

<details>
<summary>查看导出的 <code>.codegraph/</code> 目录结构</summary>

```text
./
├── AGENTS.md                 # 自动同步至项目根目录的 AI Agent 导航规则
└── .codegraph/
    ├── README.md             # 图谱总索引：统计摘要、Mermaid 组件图、God Nodes、环路与 AI 洞察
    ├── AGENT_PROMPT.md       # 离线架构分析提示词模板（支持 --report-language en|zh）
    ├── graph.json            # 完整节点、边与社区指标的机器可读导出
    ├── graph.html            # 离线 Retina HTML5 Canvas 交互式架构浏览器
    ├── components/           # 逻辑组件详情页（如 codegraph_gen_parser_ASTVisitor_.md）
    └── nodes/                # 文件与符号详情页（定义签名、双向调用链与局部 Mermaid 图）
```

</details>

---

## AI Agent 协同

1. **构建静态图谱底座**：在仓库根目录运行 `codegraph build .`。
2. **触发本地 Agent 架构分析**：在 Claude Code、Codex 或 Cursor 中发送以下指令：

   > 请读取并遵循 `.codegraph/AGENT_PROMPT.md` 中的提示要求，对本项目进行深度架构分析，并将报告写入 `.codegraph/README.md` 的 `## AI Architectural Insights` 章节中。

3. **低 Token 日常导航**：回答架构问题时先读 `.codegraph/README.md`，定位影响面与调用链时直接查阅 `.codegraph/components/` 与 `.codegraph/nodes/`。

> [!NOTE]
> 请保持 `.codegraph/README.md` 中的英文二级标题 `## AI Architectural Insights` 不变，以便后续运行 `codegraph build .` 增量更新图谱时自动保留已有架构洞察。

---

## 项目级配置

在仓库根目录放置 `.codegraphrc`（支持 JSON / TOML），可固化团队共享的扫描边界与 CI 门禁：

```json
{
  "include": ["src", "tests"],
  "exclude": ["third_party", "dist"],
  "languages": ["python"],
  "strict": true,
  "min_internal_resolve_rate": 0.95,
  "max_internal_unresolved_edges": 0
}
```

---

## More from bitsbyteslab

<sub>如果 `codegraph-gen` 对你的工程工作流有所帮助，也欢迎了解我们打造的离线原生 iOS 应用：</sub>

<br />

<p align="center">
  <a href="https://apps.apple.com/app/id6802915035">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://bitsbyteslab.com/badges/espresso-card-dark.svg" />
      <source media="(prefers-color-scheme: light)" srcset="https://bitsbyteslab.com/badges/espresso-card-light.svg" />
      <img alt="Download Espresso for iOS on the App Store — by bitsbyteslab" src="https://bitsbyteslab.com/badges/espresso-card-dark.svg" width="410" />
    </picture>
  </a>
  &nbsp;
  <a href="https://apps.apple.com/app/id6849510458">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://bitsbyteslab.com/badges/photocleaner-card-dark.svg" />
      <source media="(prefers-color-scheme: light)" srcset="https://bitsbyteslab.com/badges/photocleaner-card-light.svg" />
      <img alt="Download PhotoCleaner for iOS on the App Store — by bitsbyteslab" src="https://bitsbyteslab.com/badges/photocleaner-card-dark.svg" width="410" />
    </picture>
  </a>
</p>

<p align="center">
  <a href="https://bitsbyteslab.com">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://bitsbyteslab.com/badges/homepage-dark.svg" />
      <source media="(prefers-color-scheme: light)" srcset="https://bitsbyteslab.com/badges/homepage-light.svg" />
      <img alt="bitsbyteslab.com Homepage" src="https://bitsbyteslab.com/badges/homepage-dark.svg" height="26" />
    </picture>
  </a>
</p>

---

<div align="center">
  <sub>Released under the <a href="LICENSE">MIT License</a>.</sub>
</div>
