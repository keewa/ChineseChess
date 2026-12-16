# UCCI 协议子集

## 进程

引擎通过标准输入接收命令，通过标准输出逐行反馈，每条反馈立即刷新。命令行入口：

```powershell
py -m chinese_chess.ucci
```

输入和输出使用 UTF-8。搜索在独立线程中运行，命令读取线程可以继续接收 `stop` 和 `quit`。

## 握手

兼容命令：

```text
ucci
isready
```

`ucci` 返回名称、作者、毫秒制选项和 `ucciok`；`isready` 返回 `readyok`。

## 设置局面

支持初始局面：

```text
position startpos [moves b0c2 b9c7 ...]
```

也支持完整 FEN：

```text
position fen <FEN> [moves ...]
```

`ucinewgame` 将内置局面重置为初始局面。

`position` 中的着法链会严格重放并建立对局规则历史。搜索使用根节点以前的真实历史判断重复与长将，空着只影响搜索路径，不写入正式历史。

## 搜索

固定深度：

```text
go depth 4
```

按 UCCI 时钟限时：

```text
go time 300000 increment 0
```

默认启用毫秒制。引擎把剩余时间的一小部分作为本轮思考预算，不会耗尽全部剩余时钟。`go time` 与 `go depth` 同时出现时，两种限制都会生效。`go infinite` 用于持续搜索，直到收到 `stop`。

本实现另外支持 `go movetime <毫秒>`，把给定值直接作为这一步的搜索预算，不再按整盘剩余时间折算。它可以和 `go depth` 同时使用，两者哪个先达到就停止，例如 `go depth 64 movetime 3000`。这是界面“每步限时”使用的命令，不用于正式比赛时钟。

固定节点搜索：

```text
go depth 64 nodes 100000
```

`nodes` 是节点上限，深度同时作为上层保护。在相同局面、代码和限制下，当前搜索具有确定性，因此固定节点和固定深度都可以用于冒烟、复现局面和版本对照，具体采用哪种方式取决于要观察的问题。

搜索期间会持续输出：

```text
info depth <深度> score <分数> nodes <累计节点> time <毫秒> pv <主变化>
```

分数以轮到走棋的一方为正。搜索结束后输出：

```text
bestmove <起点终点>
```

无合法着法时输出 `nobestmove`。

## 中止与退出

- `stop` 中止当前搜索并输出当前最佳着法。
- 空闲状态收到 `stop` 时输出 `nobestmove`。
- `quit` 会中止搜索、等待搜索线程结束，再输出 `bye` 并退出。

当前子集不包含开局库、后台思考、禁止着法、置换表配置或完整比赛时钟策略。
