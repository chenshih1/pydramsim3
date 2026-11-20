# DES 建模最佳实践

本文针对**加速器模拟器把 DRAM 当作协处理器**的场景：主机有自己的时钟和事件堆，
在每个完成时刻决定下一步发什么。所有数字都在本仓库实测。

---

## 0. 一句话版本

```python
mem = Memory.from_config(name, outstanding_cap=Window.HARDWARE)   # 1. 硬件窗口
try:
    while mem.busy:
        cycles, events = mem.step(mem.completion())    # 2. 推进+取事件
        for ev in events:
            ...                                        # 3. 在该时刻决策
finally:
    mem.close()
```

---

## 1. 构造：显式指定 outstanding 窗口

```python
mem = Memory.from_config("HBM1_4Gb_x128", outstanding_cap=Window.HARDWARE)
```

实测饱和负载（HBM1，15360 bursts，40 拍计算/tile）：

| `outstanding_cap` | cycles | 带宽 | 说明 |
|---|---|---|---|
| `None` / `0` | 3081 | 106.4 GB/s（83%） | **乐观值**：允许 512 在途，硬件只有 264 |
| **`"hw"`** | 3253 | 100.7 GB/s（**79%**） | 窗口 = `channels*queue+channels` |
| `64` | 7658 | 42.8 GB/s（33%） | 过度限制，慢 2.4 倍 |

不设窗口会允许超过硬件的并发，测出的带宽无法在真实芯片上复现。

### `frontend_queue` 保持默认 `True`

实测强制 `False` 会让 gnnaccelsim 直接失败：

```
RuntimeError: DRAM submit_range parked nothing below outstanding cap
```

原因：`frontend_queue=False` 时队列满会让 `submit` 返回 `None`，依赖"总是成功"的
主机逻辑会断。只有在**明确要建模背压**时才关它。

---

## 2. 内循环：`step()` + `completion()`

```python
while mem.busy:
    cycles, events = mem.step(mem.completion())
```

实测三种写法在饱和负载下几乎同速：

| 写法 | 100k 事务耗时 |
|---|---|
| `step(completion())` | 82 ms |
| `wait()` 循环 | 86 ms（1.06x） |
| `advance(completion()) + take_events()` | 81 ms（1.00x） |

**性能不是选择依据**，选 `step` 是因为它一次拿到周期数和事件，且不会漏取。

---

## 3. `wait()` 才是「每个时刻都能插入」的语义

这是唯一不可替代的接口。6 个请求在不同周期完成、全部已缓冲时：

```
wait()        -> 1 个事件  (cycle=40)
take_events() -> 5 个事件  (cycle=44, 48, 52, 56, 60)
```

- **数据依赖 / 链式请求**：用 `wait()`，在 `ev.cycle` 这个时刻发下一笔
- **批量收集统计**：用 `take_events()`

混用会错过中间时刻：用 `take_events()` 一次拿到 5 个事件，就只能在第 60 拍做决策，
丢掉了 44/48/52/56 四个插入点。

---

## 4. 提交被拒：必须区分两种原因

```python
while mem.submit(addr, is_write, tag) is None:
    cap = mem.outstanding_cap
    if cap > 0 and mem.in_flight >= cap:
        mem.advance(mem.credit(cap))              # 窗口满
    else:
        mem.advance(mem.accept(addr, is_write))   # DRAM 队列满 / R→W 别名
    mem.take_events()
```

- 用 `credit` 等 DRAM 队列背压 → **过排空**（等到 in_flight 掉到 0，浪费周期）
- 用 `accept` 等窗口 credit → **死循环**（窗口满时 `will_accept` 仍为 True）

---

## 5. `busy` 不是「DRAM 空闲」

```python
mem.advance(mem.idle())
# busy=False, in_flight=0
mem.will_accept(0x9000, is_write=True)   # False —— 写缓冲还满着
```

`busy` 跟踪的是**回调**。DRAMsim3 对写操作在接受的下一拍就回调，而写缓冲可能还要
排很久。要判断控制器真正空闲，查 `will_accept(addr, True)`。

---

## 6. 必须定期 `take_events()`

引擎的事件缓冲**没有上限**。只推进不取会一直堆积：

```python
mem.advance(mem.idle())
# 引擎里 500 条完成事件，全部丢失
```

`step()` 自带取事件，用它可以避免这个问题。

---

## 7. 统计：`stats()` 每个 epoch 一次

```python
s = mem.stats()
s.bandwidth       # GB/s，所有 channel 求和
s.peak_bandwidth  # 引脚峰值
s.utilization     # 0..1
s.energy_pj       # 已按 tCK 换算
mem.reset_stats() # 开始下一个测量
```

`raw_stats()["0"]` 只读一个通道——8 通道 HBM 会少算 8 倍。

`stats()` 只在缓存为空时 flush 一次。DRAMsim3 每次 flush 都会把当前 epoch 重复
累加（实测 256 → 512 → 768 → 1024），所以不要重复刷新。

---

## 8. 时钟域：自己维护小数累加器

```python
self._acc += dram_cycles * tck_ns * core_ghz
whole = int(self._acc)
self._acc -= whole          # 保留余量
host_cycles += whole
```

库只提供 `cycles_to_ns` / `ns_to_cycles` 两个精确换算。**不要每拍取整**——整数截断
会累积漂移（3 次 `to_core_cycles(1, 3.0)` 之和是 0，而 `to_core_cycles(3, 3.0)` 是 6）。
这也是 `to_core_cycles` 被移除的原因。

---

## 9. 完整模板

```python
from pydramsim3 import Memory


def simulate(config, tiles, tile_bursts, compute_cycles, core_ghz):
    mem = Memory.from_config(config, outstanding_cap=Window.HARDWARE)
    tck = mem.clock_period
    acc = 0.0
    host_cycles = 0
    total_events = 0

    try:
        for t in range(tiles):
            base = 0x1000 + t * tile_bursts * 64
            i = 0
            while i < tile_bursts:
                if mem.submit(base + i * 64, False, tag=i) is not None:
                    i += 1
                    continue
                cap = mem.outstanding_cap
                if cap > 0 and mem.in_flight >= cap:
                    mem.advance(mem.credit(cap))
                else:
                    mem.advance(mem.accept(base + i * 64, False))
                total_events += len(mem.take_events())

            while mem.busy:
                cycles, events = mem.step(mem.completion())
                total_events += len(events)
                acc += cycles * tck * core_ghz
                whole = int(acc)
                acc -= whole
                host_cycles += whole

            mem.advance(mem.cycles(compute_cycles))
            acc += compute_cycles * tck * core_ghz
            whole = int(acc)
            acc -= whole
            host_cycles += whole

        mem.advance(mem.idle())
        total_events += len(mem.take_events())
        stats = mem.stats()
        return {
            "host_cycles": host_cycles,
            "dram_cycles": mem.current_cycle,
            "events": total_events,
            "bandwidth": stats.bandwidth,
            "utilization": stats.utilization,
            "energy_pj": stats.energy_pj,
        }
    finally:
        mem.close()
```

可运行版本见 [`examples/des_best_practice.py`](../examples/des_best_practice.py)。

---

## 10. 反模式速查

| 反模式 | 后果 |
|---|---|
| `outstanding_cap` 不设 | 允许超硬件并发，带宽是乐观值 |
| 用 `credit` 等 DRAM 队列背压 | 过排空，白等 |
| 用 `accept` 等窗口 credit | 死循环 |
| 只看 `stats()` 的通道 0 | 多通道少算 N 倍 |
| 每次 `get_stats()` 都刷新 | 计数重复累加（256→512→768）|
| 用 `busy` 判断 DRAM 空闲 | 写缓冲可能还满 |
| 逐拍取整换算核心周期 | 累积漂移 |
| 长时间不 `take_events()` | 事件堆积 / 丢失 |
| 逐笔 `submit` 跑静态 trace | 慢 20%（用 `submit_trace`）|
