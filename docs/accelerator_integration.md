# 加速器模拟器集成指南

本文是 `pydramsim3` 作为**加速器模拟器 DRAM 后端**的实践指南。所有数字都在本仓库
实测（DDR4-2400 / HBM1-4Gb-x128，单线程，Python 3.12）。

---

## 1. 先选对时间推进方式

这是影响正确性和性能的**唯一最大决策**。

| 你的加速器是 | 用这个 | 实测吞吐 |
|---|---|---|
| 事件驱动：算完一个 tile 才访存 | `wait()` 循环 / `submit_batch` | 77–153 ktx/s |
| 需要每个 DRAM 周期做决策（罕见） | `advance(cycles(1))` | 0.39 Mtick/s |
| 静态 trace，无数据依赖 | `submit_trace()+advance(idle())` | ~138 ktx/s |

**默认选第一种。** 只有当你真的需要逐周期判断（例如建模一个每周期都能发起请求的
流水线前端）才用锁步。

### 事件驱动模板

```python
mem = pydramsim3.Memory.from_config("HBM1_4Gb_x128", outstanding_cap=Window.HARDWARE)

mem.submit(0x1000, False, tag=1)
while mem.busy:
    for ev in mem.wait():           # 同一时间戳的所有完成
        if ev.tag == 1:
            mem.submit(0x2000, False, tag=2)   # 依赖 ev，在 ev.cycle 发起
        elif ev.tag == 2:
            mem.submit(0x3000, True, tag=3)
```

`wait()` 只返回**最早时间戳**上的事件；后续事件留在缓冲区。这意味着你在
`ev.cycle` 这个时刻插入的请求，时间戳是准确的，不会被推迟到下一批。

---

## 2. 必须设置 `outstanding_cap`

```python
Memory.from_config(name, outstanding_cap=Window.HARDWARE)   # channels*trans_queue_size + channels
```

不设（默认 `0` = 无界）时，`submit_range` / `submit_batch` 会把所有请求塞进
frontend，主机永远看不到背压，**模拟结果会偏向乐观**：你测到的带宽是"请求无限供给"
下的数字，不是真实硬件能维持的。

`"hw"` 让窗口等于硬件队列深度，主机必须等 credit——这才是加速器真实的发射约束。

需要更紧的窗口（例如建模受 MSHR 限制的核心）就传整数：

```python
Memory.from_config(name, outstanding_cap=64)
```

---

## 3. 批量发射用 `submit_batch`，不要 Python 循环

一次 tile 的独立请求（不同地址、方向、tag）用一次调用：

```python
accepted = mem.submit_batch(addrs, writes, tags)
if accepted < len(addrs):
    # 窗口满了：等 credit，再续发尾部
    mem.advance(mem.credit(mem.outstanding_cap - 8))
    accepted += mem.submit_batch(addrs[accepted:], writes[accepted:], tags[accepted:])
```

- 64 个请求：**3.9 µs**（逐笔 submit 需 63.5 µs，16x）
- 周期数与该批次逐笔 submit **完全一致**（有测试锁定）
- 返回的是"接受了多少"，不是布尔值——短计数是可续发的边界

`submit_range` 只适用于**等 stride 同方向**的连续区域，别用它在循环里拼异构请求。

---

### 统计：用 `stats()`

```python
s = mem.stats()                  # 一次拿到全部
s.bandwidth                      # GB/s，所有 channel 求和
s.peak_bandwidth                 # 引脚峰值
s.utilization                    # 0..1
s.energy_pj                      # 已按 tCK 换算成 pJ
s.per_channel[0]["num_reads_done"]
s.raw                            # 原始 JSON（需要冷门字段时）
mem.reset_stats()                # 开始新 epoch
```

`stats()` 只在缓存为空时 flush 一次（DRAMsim3 每次 flush 都会把当前 epoch
重复累加，实测 256 → 512 → 768 → 1024）。

**不要**直接读 `raw_stats()["0"]` —— HBM/HMC 有 8~16 个通道，只读通道 0 会少算
一个数量级。`raw_stats()` 仍然保留，返回未经处理的原始 dict。

**已弃用但仍可用**（会发 `DeprecationWarning`）：

| 旧接口 | 替代 |
|---|---|
| `host_bandwidth(n, cycles)` | `stats().bandwidth` |
| `print_stats()` | `stats()`（每次 epoch 只 flush 一次）|
| `num_outstanding` | `in_flight`（含 frontend）或 `debug_state` |

`num_outstanding` 与 `in_flight` 实测差一个 frontend 深度（32 vs 40），是最容易
误用的接口，所以才弃用而不是删除。

---

## 5. 能耗单位换算

DRAMsim3 的 `total_energy` 单位是 `V·mA·cycles`，**乘以 tCK(ns) 才是 pJ**：

```python
energy_pj = sum(ch["total_energy"] for ch in mem.raw_stats().values()) * mem.clock_period
```

用多通道时记得对**所有** channel 求和再乘。

---

## 5.5 请求粒度：只用 burst 也没问题

一个 burst 是 DRAMsim3 的最小传输单位（DDR4/HBM 都是 64 B）。按 burst 逐笔发会不会慢？

**DRAM 侧：完全不影响。** 同样 8192 个 burst，不管发成 8192 × 64 B 还是 32 × 16 KiB，DRAM 周期数**完全相同**（DDR4: 42089 cycles，HBM2: 2078 cycles），带宽也完全一样。

**Python 侧：有差异，但可以忽略。**

| 请求大小 | 请求数 | submit 耗时 | drain 耗时 | 总计 |
|---|---|---|---|---|
| 64 B | 8192 | 6.9 ms | 69.6 ms | 76.5 ms |
| 1 KiB | 512 | 0.9 ms | 68.1 ms | 69.0 ms |
| 16 KiB | 32 | 0.2 ms | 67.7 ms | 67.9 ms |

逐 burst 发只有 **9% 的额外开销**，其余 91% 是 DRAMsim3 必需的 ClockTick。

**真正决定吞吐的是在途请求数，不是请求大小：**

| outstanding 窗口 | DDR4 利用率 | 平均延迟 | HBM2 利用率 | 平均延迟 |
|---|---|---|---|---|
| 1 | 17% | 23 cyc | 1% | 19 cyc |
| 8 | 64% | 36 cyc | 6% | 24 cyc |
| 32 | 72% | 165 cyc | 18% | 40 cyc |
| 64 | 77% | 314 cyc | 30% | 50 cyc |
| 128 | 77% | 628 cyc | 53% | 56 cyc |
| 264 | 77% | 1264 cyc | **90%** | 66 cyc |

结论：**吞吐是用延迟换来的**（Little's law）。按 burst 访问完全可行，陷阱是"一次只发一个"——那样只有 17%（DDR4）或 1%（HBM2）的带宽。

注意 HBM2 有 8 个通道，需要 **264** 个在途请求才能饱和；DDR4 单通道 64 个就够。窗口深度要和通道数匹配。

---

## 6. 延迟指标的含义

`Completion.latency` = 从 `submit` 到完成回调的周期数，**含 frontend 排队时间**。

实测：队首请求 39 周期，积压 60 个请求后最大到 397 周期。这是对的——它反映的是
"这个请求在系统里待了多久"。但要注意：

- 想要**纯 DRAM 服务时间**（不含排队），必须在队列空闲时逐个发出
- `raw_stats()["0"]["average_read_latency"]` 是 DRAMsim3 自己的直方图，与
  `Completion.latency` 的平均值**完全一致**（实测差 0.000），可以用作交叉验证

---

## 6.5 一个事务覆盖多少字节？

**DRAMsim3 以 burst 为单位建模。** 地址的低 `log2(burst_size)` 位在解码前就被移掉了
（`Config::AddressMapping` 里 `hex_addr >>= shift_bits`），所以同一个 64 B 块内的
任何偏移都映射到同一 DRAM 位置。

但要注意三个细节：

**1. 回调原样返回你提交的地址，不做对齐。**

```python
mem.submit(0x100001, False)   # 块内偏移 1
mem.take_events()[0].addr     # -> 0x100001，不是 0x100000
```

可以安全地当作自己的 key 使用。

**2. 同一地址的重复请求会被合并成一条 DRAM 命令。**

实测 64 次读同一地址：

| 提交 | 完成事件 | DRAM 读命令 | 周期 |
|---|---|---|---|
| 64 次同一地址 | 64 | **1** | 40 |
| 64 个块内偏移 | 64 | 64 | 418 |
| 64 个不同 burst | 64 | 64 | 418 |

重复请求的完成事件照样返回，而且**共享同一条命令的完成时刻和延迟**（4 笔同地址
延迟都是 39 周期，cycle 都是 40）。这就是为什么重复读热地址会报出超过峰值的
"带宽"——它没有消耗真实的 DRAM 带宽。

**3. 块内偏移不会被合并，反而浪费 DRAM 时间。**

`0x100000` 和 `0x100001` 落在同一个 burst，但会各自产生一条命令，代价和访问两个
不同 burst 完全相同（418 周期）。**所以一定要按 `burst_size` 对齐、一个 burst 一笔事务。**
访问一个 64 B 块内的 4 个不同字节，不会让你"顺带"拿到整块。

```python
addr = (addr // mem.burst_size) * mem.burst_size   # 对齐
```

规范用法：

```python
burst = mem.burst_size
addrs = base + np.arange(n) * burst      # 一个 burst 一笔
mem.submit_batch(addrs, writes, tags)
```

---

## 6.6 预取（prefetch）怎么做

硬件预取器提前发读，用计算时间掩盖 DRAM 延迟。在这套库上就是"提前 submit、之后再对账"，
但有三个行为必须搞清楚。

### 1. 在途的预取会自动吃掉同地址的需求请求

```python
mem.submit(0x1000, False, tag=1)   # prefetch
mem.submit(0x1000, False, tag=2)   # demand，此时 1 还在途
```

实测：只产生 **1 条 DRAM 命令**，两个完成事件共享**同一个 cycle 和同一个延迟**。
所以不需要软件去重，但要知道两个回调都会触发。

### 2. 已完成的预取不会留下缓存

```python
mem.submit(0x1000, False); mem.advance(mem.idle())   # 预取完成并被消费
mem.advance(mem.idle()); mem.take_events()
mem.submit(0x1000, False); mem.advance(mem.idle())   # 再读一次 -> 又一条命令
```

DRAMsim3 不保留已完成的数据。**预取到的行必须由主机自己缓存**，需求访问命中软件缓冲区，
否则等于白预取。

### 3. 预取和需求请求抢同一个 outstanding 窗口

```python
mem = Memory.from_config(name, outstanding_cap=16)
mem.submit_range(base, 16, burst, False)   # 预取把 16 个 credit 全占了
mem.submit(addr, False)                     # -> None，需求请求被饿死
```

必须给需求流量预留窗口：

```python
cap = 16
reserve = 4
mem.submit_range(prefetch_base, cap - reserve, burst, False, tag=PREFETCH)
mem.submit(demand_addr, False)      # 仍有 credit
```

### 预取收益实测

每 tile 1 个 burst、计算 60 DRAM 周期、64 个 tile（DDR4-2400）：

| lookahead | 完成周期 | 相对串行 |
|---|---|---|
| 0（串行） | 5714 | 1.00x |
| 1 | 3880 | 1.47x |
| 4 | 3880 | 1.47x |
| 32 | 3880 | 1.47x |

**只要超前 1 个就能拿到全部收益**（1.47x），因为 60 周期的计算足够覆盖一次读延迟。
再多超前量不会更快——此时已到达计算受限下界 3840，实测 3880（高 1%）。

> 注意：上表所有深度都收敛到同一数值，说明饱和点很低。如果计算时间短于 DRAM 延迟
> （例如计算 20 周期、读延迟 40 周期），就需要更深的 lookahead，收益也会更明显。

### 推荐写法

```python
class Prefetcher:
    def __init__(self, mem, depth=4, reserve=4):
        self.mem, self.depth, self.reserve = mem, depth, reserve
        self.buffer = {}          # addr -> 已预取
        self.queue = []           # 待预取地址

    def prefetch(self, addr):
        if addr in self.buffer:
            return
        # 只在不侵占需求 credit 的前提下发
        if self.mem.in_flight >= self.mem.outstanding_cap - self.reserve:
            return
        self.mem.submit(addr, False, tag=addr)   # 用地址当 tag，便于对账

    def consume(self, completions):
        for ev in completions:
            if ev.tag in self.queue:             # 预取完成
                self.buffer[ev.addr] = True
                self.queue.remove(ev.tag)

    def demand(self, addr):
        if self.buffer.pop(addr, None):
            return True                          # 命中，不碰 DRAM
        self.mem.submit(addr, False)
        return False
```

要点：**用地址（或稳定的行号）做 tag**，这样完成事件能直接回填缓冲区；
需求命中时代码路径完全不碰 DRAM。

---

### 集成到真实加速器模拟器（gnnaccelsim / PipeGCN）

gnnaccelsim 的 PipeGCN 已经自带预取：`prefetch_x()` / `prefetch_a()` 用缓冲区
容量（`x_buf_bytes` / `a_buf_bytes`）限制在途字节，本质就是预取深度控制。
所以不需要在库侧新增机制，价值在于**调参有据可依**。

用它的结构建模（HBM1，每特征行 256 B，400 行，消费端每行计算 N 周期）：

| 预取深度 | 计算 10 | 30 | 60 | 120 |
|---|---|---|---|---|
| 1 行 | 9299 | 17857 | 29954 | 55660 |
| 2 行 | 4847 | 12725 | 24507 | 48634 |
| 4 行 | 4273 | 12364 | 24018 | 48018 |
| 8 行 | 4218 | 12018 | 24018 | 48018 |
| 32 行 | 4018 | 12018 | 24018 | 48018 |

（单位：DRAM 周期；`examples/prefetch_depth.py` 可复现）

相对深度 1 的加速：

| 深度 | 计算 10 | 30 | 60 | 120 |
|---|---|---|---|---|
| 2 | 1.92x | 1.40x | 1.22x | 1.14x |
| 4 | 2.18x | 1.44x | 1.25x | 1.16x |
| 8+ | 2.20x | 1.49x | 1.25x | 1.16x |

读法：

- **深度 1 → 2 是最大跳跃**。只留一行在途等于没有流水。
- **深度 8 之后完全饱和**，8/16/32 三档完全相同。
- **计算越长，预取越不重要**：计算 120 周期时深度 1 和 32 只差 16%。

所以 `x_buf_bytes` / `a_buf_bytes` 只需保证在途约 **4~8 行**即可，再增大收益为零。
这正好解释了 PipeGCN 里 `x_buf_bytes` 这种 KB 级预算为何够用——它换来的是几十行深度，
远超饱和点。

**不建议把它的 KB 级 chunk 改成 burst 级预取。** 实测两种路径 DRAM 周期完全相同
（21087 vs 21087），而 `prefetch_a` 的列合并（`coalesce_max_cols`）本身就需要
KB 级粒度才能把短 CSC 列拼成对齐的 burst。

---

## 6.7 稀疏格式（CSR / CSC / COO）怎么读

稀疏矩阵的核心矛盾：**行很短，但 burst 是 64 B 固定粒度**。实测一个幂律图
（N=4096，平均度 8.4，p99 度 98）：**89% 的行不足一个 burst**。

直觉会说"把每行 pad 到 burst 边界"，实测**恰好相反**。

读取 `col` 数组（int32，137 KB 载荷，HBM2）：

| 布局 | 提交 burst | 唯一 burst | 周期 | 说明 |
|---|---|---|---|---|
| CSR 逐行（不 pad） | 6005 | **2154** | 606 | 相邻短行共享 burst |
| CSR 逐行（pad 对齐） | 5254 | 5254 | 1374 | 每行独占 burst，**2.3x 时间** |
| CSR 整数组顺序读 | 2154 | 2154 | 606 | 同上，但只提交一次 |
| CSC 逐列 | 6004 | 2154 | 606 | 与 CSR 完全对称 |
| COO 打包 12 B/entry | 6460 | 6460 | 1694 | 体积 3x，但完全顺序 |

### 三条结论

**1. 不要 pad，相邻短行本来就共享 burst。**

数组是连续的，第 r 行末尾和第 r+1 行开头常落在同一个 burst 里。逐行读会**重复提交**
同一个 burst（6005 次提交只有 2154 个唯一），DRAMsim3 会合并成一条命令，
所以 DRAM 时间与整数组顺序读**完全相同**（606 周期）。

padding 反而给每行分配独立 burst，把连续数据打散：5254 个唯一 burst，
**2.3 倍周期**。只有消费端强制要求行对齐（如向量化加载）时才值得。

**2. 代价在"提交次数"，不在带宽。**

逐行读多花了 6005 - 2154 = 3851 次 `submit` 调用（约 1.2 µs/次 ≈ 4.6 ms Python 开销），
但 DRAM 时间一样。所以：

```python
# 慢在 Python 往返，不快在 DRAM
for r in range(N):
    mem.submit_batch(addrs_of_row(r), ...)      # 6005 次调用

# 快 2.8x：整数组一次发
aligned = (base + np.arange(total_bursts) * burst).astype(np.uint64)
mem.submit_batch(aligned, np.zeros(total_bursts, dtype=bool))
```

**先读 `ptr`（小数组，进 cache），再整段流式读 `col` / `val`**，不要在 Python 里逐行发。

**3. CSC 与 CSR 等价；COO 用体积换顺序。**

同度分布下 CSC 和 CSR 的唯一 burst 数与周期**完全相同**（2154 / 606）。选择取决于
你的访问方向（Pull 用 CSR，Push 用 CSC），不是性能。

COO 是 12 B/entry（多了 row 索引），体积 3x，但完全顺序、无行尾浪费。
**当 nnz 不大或行极短时，COO 反而更简单高效**；当 nnz 大且行较长时 CSR 更省带宽。

### 推荐做法

```python
# 1. 小索引数组常驻（ptr 只有 N*8 字节）
ptr = matrix.indptr

# 2. 大数组整段流式读，不按行切
n_bursts = (nnz * 4 + burst - 1) // burst
col_addrs = (col_base + np.arange(n_bursts) * burst).astype(np.uint64)
mem.submit_batch(col_addrs, np.zeros(n_bursts, dtype=bool))

# 3. 消费端按 ptr 在内存里切片，不再访问 DRAM
```

如果必须按行访问（例如行稀疏到无法整段读），至少**按 burst 合并相邻行**，
别让每行独立成一次请求。

---

### CSR/CSC 三个数组的读取原则

三个数组角色完全不同，**不能用同一种方式读**。实测（N=4096，nnz=34453，HBM2）：

| 数组 | 字节 | 占比 | burst | 周期 | 复用 |
|---|---|---|---|---|---|
| `ptr` | 32776 | 10.6% | 513 | 160 | 每行读 2 次 |
| `indices` | 137812 | 44.7% | 2154 | 606 | 每项 1 次 |
| `data` | 137812 | 44.7% | 2154 | 606 | 每项 1 次 |

| 读法 | 周期 |
|---|---|
| 三个数组都从 DRAM 流式读 | 1246 |
| `ptr` 驻留片上 | **1118（-10.3%）** |

#### 原则一：`ptr` 只读一次，然后驻留

`ptr` 是唯一有复用的数组：第 r 行读 `ptr[r]` 和 `ptr[r+1]`，而 `ptr[r+1]`
正是第 r+1 行的起点，所以 2N 次读取会塌缩到 N 个条目上。它只占 10.6% 字节，
却贡献了 10% 的时间收益。

**做法**：`ptr` 在 SpMV 开始前整段读入片上（或直接常驻），之后的行循环完全不再访问 DRAM。

```python
ptr = matrix.indptr.copy()      # 一次读入，之后全用这个副本
```

**不要**在行循环里重新读 `ptr[r]`——即使 DRAMsim3 会合并重复地址，
真实硬件上那是 2N 次 cache miss。

#### 原则二：`indices` / `data` 整段流式读，不按行切

这两个数组每字节只用一次，**没有任何复用**，所以：

- 一次 `submit_batch` 发完整段，不要逐行发
- 拆成两个独立数组（SoA）还是交错成 8 B/项（AoS），**DRAM 流量完全相同**
  （4308 vs 4307 burst）。按你计算单元的需要选，不用为 DRAM 妥协

```python
n_bursts = (nnz * 4 + burst - 1) // burst
mem.submit_batch((idx_base + np.arange(n_bursts) * burst).astype(np.uint64),
                 np.zeros(n_bursts, dtype=bool))
```

#### 原则三：读取顺序不影响总流量

三个数组一起发（4821 burst）还是分开发（4820 burst），**总流量相同**。
区别只在于 Python 往返次数和 `ptr` 是否留在 cache 里。

所以顺序随你，但建议：**先 `ptr`（小、快、要复用），再 `indices`，最后 `data`**——
这样 `ptr` 到达时最热。

---

## 6.8 接口全景与等价关系

`Memory` 有 47 个公开成员。看起来多，但分组清晰，**没有真正的功能重复**——下面列出
容易混淆的对照，以及实测得出的等价关系。

### 三种推进方式（语义不同，不可互替）

| 方法 | 返回 | 停在哪里 | 实测（单笔读，DDR4） |
|---|---|---|---|
| `wait()` | 事件 | 下一个完成时间戳 | cycle 40 |
| `advance_to(t)` | 事件 | `min(t, 下个完成)` | `advance_to(10000)` → 40 |
| `advance_until(t)` | 事件 | `t` 或 tag-done | `advance_until(10000)` → 10000 |

`wait()` 等价于 `advance_to(很大值)`，只是多了 `max_cycles` 超时保护。名字保留是因为
它是 DES 主机最常用的入口。

### 片上/片外都是 DES 时：`step()` 与时钟域

主机有自己的时钟，DRAMsim3 按 DRAM 周期计数。

```python
# 一次调用拿到「推进了多少周期」和「发生了什么」
n, events = mem.step(mem.completion())

# 时钟域换算（只有这两个方向；核心频率请自己乘除并保留小数余量）
mem.cycles_to_ns(100)       # 100 DRAM 周期 -> ns
mem.ns_to_cycles(200.0)     # ns -> DRAM 周期（向下取整）
```

实测（HBM1，tCK = 2.0 ns）：

| 调用 | 结果 |
|---|---|
| `cycles_to_ns(100)` | 200.0 ns |
| `ns_to_cycles(200.0)` | 100 |
| `ns_to_cycles(201.0)` | 100（向下取整）|

往返 `ns_to_cycles(cycles_to_ns(n)) == n` 精确成立（有测试）。

**主机频率换算不要每拍取整**：`to_core_cycles` 这类函数已被移除，因为整数截断
会累积漂移。正确做法是自己维护小数累加器：

```python
self._acc += dram_cycles * tck_ns * core_ghz
whole = int(self._acc); self._acc -= whole
```

### 时间推进：`advance()` + 类型化停止条件（推荐）

单一入口，停止条件用**类型化构造器**——拼错名字或传错类型是静态错误，不是运行时静默错跑：

```python
mem.advance(mem.completion())                    # 下一个完成回调
mem.advance(mem.cycles(100))                     # 正好 100 个时钟
mem.advance(mem.cycles(10**6, stop_on_tag=True)) # 上限，或 tag 配额归零
mem.advance(mem.until(10_000))                   # 主机 deadline，停在首个完成
mem.advance(mem.until(10_000, stop_on_completion=False))   # 跑满 deadline
mem.advance(mem.idle())                          # 排空
mem.advance(mem.credit(8))                       # 等 in_flight 降到 8 以下
mem.advance(mem.accept(addr, True))              # 等该地址可被接受
mem.take_events()                                # 取走事件
```

mypy 实测能捕获这些误用：

| 写法 | 报错 |
|---|---|
| `mem.advance()` | `Missing positional argument "cond"` |
| `mem.advance(100)` | `incompatible type "int"; expected "Cycles \| Until \| ..."` |
| `mem.advance(mem.cycles("100"))` | `incompatible type "str"; expected "int"` |
| `mem.advance(mem.credti(8))` | `no attribute "credti"; maybe "credit"?` |
| `mem.advance(mem.until())` | `Missing positional argument "cycle"` |

旧专名方法保留为薄别名，实测与新写法**逐周期等价**：

| 旧方法 | 等价新写法 |
|---|---|
| `tick(n)` | `advance(cycles(n))` |
| `advance_by(n)` | `advance(cycles(n, stop_on_tag=True))` |
| `advance_until_completion()` | `advance(completion())` |
| `advance_until_in_flight_below(c)` | `advance(credit(c))` |
| `advance_until_accept(a, w)` | `advance(accept(a, w))` |

### 三种"推进并取事件"（语义不同）

| 方法 | 返回 | 停在哪里 | 实测（单笔读，DDR4） |
|---|---|---|---|
| `wait()` | 事件 | 下一个完成时间戳 | cycle 40 |
| `advance_to(t)` | 事件 | `min(t, 下个完成)` | `advance_to(10000)` → 40 |
| `advance_until(t)` | 事件 | `t` 或 tag-done | `advance_until(10000)` → 10000 |

`wait()` 等价于 `advance_to(很大值)`，只是多了 `max_cycles` 超时保护。

### 批量提交（粒度不同）

| 方法 | 输入 | 用途 |
|---|---|---|
| `submit` | 单笔 | 事件驱动主机的常规路径 |
| `submit_range(addr, count, stride)` | 等 stride 连续区 | 顺序流 |
| `submit_batch(addrs, writes, tags)` | ndarray 三元组 | 异构批量（最快） |
| `submit_trace(addrs, writes)` | ndarray / 任意序列 | 整条 trace，自动等 credit |

`submit_trace` 之后要 `advance(idle())` 排空，再 `take_events()` 取事件。
静态 trace 实测 ~138 ktx/s；分块 `submit_batch` 是 ~119 ktx/s。

### 取事件（性能分档）

| 方法 | 返回 | 场景 |
|---|---|---|
| `pull()` | `list[Completion]` | 常规 |
| `pull_arrays()` | 5 个 ndarray 列 | 百万级事件 |
| `completions()` | 生成器 | 边推进边消费 |

三者消费**同一个缓冲区**，混用不会重复交付（有测试保证）。

### 占用计数（三个不同口径）

| 属性 | 含义 | 实测（队列满时） |
|---|---|---|
| `num_outstanding` | 只在 DRAMsim3 内 | 32 |
| `in_flight` | DRAMsim3 + frontend | 40 |
| `frontend_size` | 只在软件队列 | 8 |
| `busy` | `in_flight > 0` 的派生 | — |

### 带宽（来源不同，数值可交叉验证）

| 来源 | 含义 |
|---|---|
| `stats().bandwidth` | DRAMsim3 的 `average_bandwidth`，所有 channel 求和 |
| `stats().peak_bandwidth` | `channels*burst/(burst_cycle*tCK)`，引脚峰值 |
| `stats().utilization` | 前者 / 后者 |
| `stats().energy_pj` | 原始 V·mA·cycles × tCK |

`raw_stats()` 仍保留，返回未经处理的逐通道 JSON dict——需要冷门字段时用它，
但读带宽一律用 `stats()`，否则 8 通道 HBM 会少算 8 倍。

---

## 7. 地址空间与通道交织

```python
mem.memory_size       # channels * channel_size，字节
mem.channel_of(addr)  # 走 DRAMsim3 同一套映射
```

**不要超出 `memory_size`**。超出后 DRAMsim3 会回绕，多个逻辑对象会映射到同一物理
位置，产生本不存在的行冲突。分配器应该像这样：

```python
class Allocator:
    def __init__(self, mem, base=1 << 20):
        self.mem, self.base, self.next = mem, base, base
    def alloc(self, size):
        addr = (self.next + self.mem.burst_size - 1) & ~(self.mem.burst_size - 1)
        if addr + size > self.mem.memory_size:
            self.next = self.base
            addr = self.next
        self.next = addr + size
        return addr
```

### 通道映射：先查再假设

不同 `.ini` 的映射差别很大，**不要凭直觉"手动交织"**。实测 `HBM2_8Gb_x128`
（`rorabgbachco`，8 通道）：

| 访问模式 | 带宽 | 占用通道 |
|---|---|---|
| 连续 64 B 线性 | 252.3 GB/s（99% 峰值） | 8/8 |
| 8 KiB stride | 15.7 GB/s（6%） | 2/8 |
| 4 MiB 窗口随机 | 77.8 GB/s（30%） | 8/8 |
| 只压单通道 | 29.7 GB/s（12%） | 1/8 |

关键结论：

- **线性访问在这张映射上本来就是通道并行的**（每 2 KiB 换一个通道）。常见的
  "必须手动交织否则损失 7/8" 的经验在这里**不成立**，手动交织反而可能变慢。
- 真正的杀手是 **stride 造成的行激活**（6%）和 **地址空间被限制在单通道**（12%）。
- 用 `mem.channel_of(addr)` 验证你的布局，别猜。每通道连续粒度：

```python
c0 = mem.channel_of(base)
span = 0
while mem.channel_of(base + span) == c0:
    span += mem.burst_size      # HBM2: 2048 B
```

### 行缓冲复用会算出超过峰值的"带宽"

重复读同一行（32 个地址循环 256 次）会报 **5577 GB/s，超过 256 峰值 22 倍**。
原因：DRAMsim3 的 `average_bandwidth` 统计的是**已服务 burst 数**，不是引脚传输。
这类数字只能用于相对比较，**不能当带宽结论**。见 `examples/hbm2_channels.py`。

---

## 8. 生命周期

```python
with pydramsim3.Memory.from_config(name) as mem:
    ...
# close() 幂等；之后任何调用抛 RuntimeError("Memory is closed")
```

`close()` 会删掉默认的临时工作目录。想保留 `dramsim3.json` 就显式传
`working_dir=`。

---

## 9. 已知限制

| 限制 | 影响 | 规避 |
|---|---|---|
| DRAMsim3 `ClockTick` ~2.3 µs/周期 | 10 万周期 ≈ 0.23 s | 用 `advance_by` 跳过大段空闲；不要逐周期 tick |
| `busy` 是"回调未完成"，不是"无缓冲事件" | 漏取事件 | 取事件一律用 `pull()` / `completions()` |
| 写入完成回调比接受早 1 周期 | `in_flight` 归零不代表写缓冲已排空 | 需要真实空闲时查 `will_accept(addr, True)` |
| 同地址"读后写"会被暂扣 | `submit` 返回 `None` | `frontend_queue=False` 时用 `advance(accept(addr, True))` 等它 |
| 热路径里反复 `raw_stats()` | flush 一次 415 µs | 读缓存；新 epoch 用 `reset_stats()` |
| 手动反复 `print_stats()` | **重复计数**（256→512→768） | 不要手动 flush，用 `raw_stats()` |

---

## 10. 完整示例

- `examples/gnn_layer_memory.py` —— 周期堆 + 请求级回调 + 有限窗口（推荐起点）
- `examples/accelerator_sim.py` —— 最简 tile 读写
- `tests/test_gnnaccelsim_host.py` —— 上述契约的可执行规格

---

## 性能参考

| 操作 | 成本 |
|---|---|
| `current_cycle` | 0.24 µs |
| `in_flight` | 0.32 µs |
| `will_accept` | 0.80 µs |
| `tick(1)` | 1.06 µs |
| `submit` | 1.2 µs |
| `submit_batch` (64) | 3.9 µs |
| `raw_stats(refresh=True)` | 415 µs |
| 一次 `ClockTick`（DRAMsim3 内部） | ~2.3 µs |

结论：**API 往返比 DRAM 仿真本身便宜一个数量级**，所以不要在 Python 侧做过度的
请求合并；真正的瓶颈永远是需要仿真多少个 DRAM 周期。
