# ZML — Zinc Machine Language

[Syntax](./Language.md)

ZML 是一门面向张量计算与自动微分的轻量脚本语言，自带解释器 `zinc_ml`。解释器内嵌张量算子与反向传播，可在不依赖 Python 的情况下训练小型神经网络，例如示例 `xor.zml` 直接完成 XOR 任务：loss 从 0.245179 降到 0.00707183，输出 `Tensor(4x1)`：0.1019 / 0.9397 / 0.9382 / 0.1019。

- 语言：ZML，脚本后缀 `.zml`
- 实现：C11（`zinc_ml.c`）与 C++17（`zinc_ml.cpp`）两个版本，行为一致
- 许可：MIT
- 版本：0.1.0
- 仓库：<https://github.com/eppa74/ZML>

## 特性

- 值类型统一：`nil`、`bool`、`num`、`str`、`table`、`func`、`tensor`
- 内置张量与自动微分，反向传播直接由解释器驱动
- 张量算子以多线程实现（无 GIL），算子性能接近原生 C++
- 模块系统：`import` / `import ... as` / `export`，支持缓存与循环导入检测
- 无第三方依赖：C 版只需 `cc` 与 `-lm`，不依赖 libc++，便于交叉编译与打包
- 内嵌 PRELUDE 以 `native()` 注册标准函数（如 `tensor.zeros`、`nn.Linear`）

## 构建

C 版（推荐）：

```sh
cc -O2 -std=c11 -D_GNU_SOURCE -D_DEFAULT_SOURCE -pthread zinc_ml.c -o zinc_ml -lm
```

C++ 版：

```sh
clang++ zinc_ml.cpp -O2 -std=c++17 -pthread -o zinc_ml
```

在 Termux（Android）上，请不要把可执行文件放在 `/storage/emulated/0` 下直接运行，该分区禁止执行（`Permission denied`）；即使 `chmod +x` 也不生效。把二进制输出到 `$HOME` 或 `$PREFIX/bin`：

```sh
cc -O2 -std=c11 -D_GNU_SOURCE -D_DEFAULT_SOURCE -pthread zinc_ml.c -o $HOME/zml -lm
chmod +x $HOME/zml
$HOME/zml 你的脚本.zml
```

## 运行

```sh
./zinc_ml xor.zml
```

脚本后缀为 `.zml`（不是 `.xml`）；解释器按路径查找文件，后缀写错会报 `cannot open ...`。

## 语言概览

### 值与作用域

变量定义在词法环境中，模块和脚本各有独立顶层作用域；主脚本的局部变量对模块不可见，模块未导出的名字也不会泄漏到调用方。

### 张量与自动微分

张量是一等值类型，支持 `tensor.zeros` 等构造方式以及 `nn.Linear` 等内嵌标准组件。运算自动构建反向图，调用反向传播即可得到梯度，用于示例中的 XOR 训练。

### 模块系统

模块就是一个 `.zml` 文件，用 `import` 引入：

```zml
import "lib/常量.zml" as 常量
import "lib/嵌套/底层模块"
```

- `import "path"` 直接并入当前作用域；`import "path" as alias` 以命名空间方式访问（如 `常量.VERSION`、`常量.LIMITS.max`、`常量.greet()`）
- 可以省略 `.zml` 后缀，也可以使用绝对路径
- 需要导出的符号用 `export` 标记，未导出的内容保持私有
- 相对路径以当前脚本所在目录为基准解析；找不到时回退到 `$ZML_PATH`（默认 `$PREFIX/share/zml/lib`）
- 每个模块只执行一次并缓存，重复 `import` 复用同一份导出表
- 循环导入会被拦截并报错 `循环导入：循环A.zml -> 循环B.zml -> 循环A.zml`，不会返回半成品
- 缺失模块报错：`找不到模块: lib/不存在.zml`
- 运行时状态：`loaded_modules`（已加载模块数）、`current_script`（主脚本路径）
- 模块内可直接调用全局 native 函数与 PRELUDE（如 `tensor.zeros`、`nn.Linear`）

## 示例

| 文件 | 说明 |
| --- | --- |
| `xor.zml` | 用张量与自动微分训练 XOR，打印 loss 与预测结果 |
| `lib/常量.zml` | 模块导出示例（`VERSION`、`LIMITS`、`greet` 等） |
| `lib/嵌套/底层模块.zml` | 嵌套相对路径导入 |
| `lib/循环A.zml`、`lib/循环B.zml` | 循环导入检测 |
| `模块测试.zml` | 模块系统测试，19 项全部通过 |

## 性能

- 张量算子直接调用底层实现，与原生 C++ 处于同一水平，相比纯 Python 快 10～100 倍
- 脚本控制流层比 CPython 快约一个量级
- 解释器启动快，适合小脚本和交互式实验

## Termux 打包

Termux 打包文件位于 `pkg/zml/build.sh`，安装后提供 `$PREFIX/bin/zinc_ml` 与 `$PREFIX/share/zml/xor.zml`，可用 `pkg install zml` 获取（官方仓库合并后生效）。

## 路线图

当前实现为纯解释器，PRELUDE 由 `native()` 内嵌注册，尚未自举。自举路径：

1. 模块系统（已落地）
2. 将 PRELUDE 改写为纯 ZML 库文件
3. 启动时按 `$ZML_PATH` 自动 import 库文件

验收标准：移除内嵌 PRELUDE 后，解释器仍能运行 `xor.zml`。

## 许可

MIT License