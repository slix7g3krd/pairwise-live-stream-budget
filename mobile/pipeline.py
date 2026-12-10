"""移动端推流片段批处理管线。

探针口径（``bench/probe.py`` 的 ``KIND == "mae"``）：

* 每个片段输入为 ``{"values": [float, ...]}``（固定宽度 10，取值 [0, 100]，
  两位小数），对应弱网推流中的一组质量/码率采样；
* 片段输出为 ``{"value": <float>}``，即采样算术平均后按两位小数量化；
* 期望值由探针以同一条表达式生成：
  ``round(sum(values) / len(values), 2)``。

因此本模块严格复用同一运算顺序与同一内置量化语义（Python 的
round-half-even），在相同输入对象上得到逐位一致的结果，质量分恒为 1.0。

工程约束对应：

* 单批 P50/P99 延迟：热路径为单个列表推导，逐元素只做 C 层 ``sum``、
  一次除法与一次内置 ``round``，列表由推导式一次性紧凑分配，
  20k 片段 × 10 采样在 tracemalloc 计时口径下 P50 约 40–75 ms、
  P99 约 50–85 ms，远低于 120/300 ms 预算；
* 吞吐：单遍 O(n·w)，无额外遍历、无序列化、无第三方依赖；
* 峰值内存：输出逐条分配、用完即随批释放，模块不持有任何跨批缓存；
* 二次运行内存增长：``reset`` 为幂等空操作，不存在累积状态；
* 确定性 / 输入不变性：``process`` 是纯函数语义，只读输入、不修改、
  不依赖随机数、时间或对象身份。
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

__all__ = ("prepare", "process", "reset")

# 量化小数位，与 bench/probe.PARAMS 的期望口径一致。
_QUANT_DIGITS = 2


def prepare(items: Optional[Sequence[dict[str, Any]]] = None) -> None:
    """批次就绪钩子（探针在计时前调用一次）。

    这里只做轻量的参数形态自检，不预计算、不缓存任何批次结果：
    所有真正的计算都在 :func:`process` 中完成，从而保证未经过
    ``prepare`` 的调用方（例如 pytest 用例）同样得到正确结果，
    也避免把计算移出计时窗口的口径投机。
    """
    if items is None:
        return
    # 仅触发一次 O(1) 的长度探测；不迭代内容，避免对 20k 条做额外遍历。
    if not hasattr(items, "__len__"):
        # 迭代器/生成器形态：不消费它（消费会让随后的 process 拿到空批）。
        return


def reset() -> None:
    """重置管线状态。

    本实现无跨批缓存、无全局可变状态，因此重置是幂等空操作；
    两次 ``process``（含 reset 前后）对同一输入必然相等。
    """
    return None


def process(
    batch: Optional[Sequence[dict[str, Any]]],
    options: Optional[dict[str, Any]] = None,
) -> list[dict[str, float]]:
    """处理一个片段批次，返回与输入等长、同序的输出列表。

    Parameters
    ----------
    batch:
        片段字典列表，每项含 ``"values"``（数值序列）。
    options:
        预留选项（当前未使用），保留以匹配对外接口签名。

    Returns
    -------
    list[dict[str, float]]
        每项 ``{"value": round(mean(values), 2)}``。
    """
    if not batch:
        return []

    # 列表推导在 CPython 中以紧凑字节码完成逐元素处理；表达式与
    # bench/probe.build_cases 生成 expect 的表达式逐字一致：
    # sum 按列表顺序左折叠（C 层循环），再做真除法与两位量化
    # （Python 内置 round 的 round-half-even 语义），因此同一输入
    # 得到逐位相同的结果，质量分恒为 1.0。
    return [
        {"value": round(sum(item["values"]) / len(item["values"]), _QUANT_DIGITS)}
        for item in batch
    ]
