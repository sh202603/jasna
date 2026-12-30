> **支持者模型的正版许可证码只能通过 [Ko-fi](https://ko-fi.com/kruk2)、[Unifans](https://app.unifans.io/c/kruk2) 或 [闲鱼](#在闲鱼购买) 获取。**

[English](README.md) | [日本語](README.ja.md) | [**中文**](README.zh.md)

# <img width="32" src="https://github.com/Kruk2/jasna/blob/main/assets/jasna-logo.png?raw=true" /> Jasna

Jasna 使用显卡修复视频和图片里的马赛克。使用 BasicVSR++ 修复视频是免费的。
LTX 和静态图片修复功能供支持者使用。

> ### ⚙️ 这是 Jasna 的 `+modi` 分支
>
> ## ⚠️ 仅由公开源码构建。LTX 修复仅限自训练模型。
>
> **本分支只包含 Jasna 源码中公开的部分。** 私有子模块 `jasna/protection`（许可证激活以及加密的支持者模型的解密）**不在其中**，因此 **UNet 4x 和 SD 1.5 在本构建中不可用，LTX 仅能使用自训练模型或转换后的公开权重**。LTX 模型权重以加密形式（`.enc`）分发，只有官方发布版能解密：使用发布版权重时，`--restoration-model-name ltx` 和 GUI 的 LTX 模式在这里会失败，`--ltx-trial` 只测速度、不做任何修复。如需发布版 LTX 权重或支持者模型，请使用官方 [**Kruk2/jasna**](https://github.com/Kruk2/jasna) 发布版。不过 jasna 的 LTX 推理路径本身是公开代码，可以加载明文 safetensors：[docs/en/ltx_lora_training.md](docs/en/ltx_lora_training.md)（英文）介绍如何用公开的 LTX-2.3 检查点和在马赛克/原图对上训练的 IC-LoRA 为其构建模型。其他一切（检测、BasicVSR++ 修复、RTX/TVAI 二级修复、区间编辑器、VR180、流媒体、导出后操作）均正常工作。
>
> 基于上游 [Kruk2/jasna](https://github.com/Kruk2/jasna) **v0.13.2** 的改版构建，新增：
>
> - **BasicVSR++ 的二级修复**：**SwiftVR**（`--secondary-restoration swiftvr-inline`）和 **SwiftVR distill**（`swiftvr-distill`），均仅限 CLI；以及 **RTX Super Res** 的两个额外参数（`--rtx-strength`、`--rtx-highbitrate`）。参见 [docs/en/swiftvr.md](docs/en/swiftvr.md)。
> - **LTX 窗口锐化**（LTX 模型 + `--secondary-restoration rtx-super-res`）：在 LTX 的合成阶段、LTX 自身混合之前，对每个窗口画布施加 RTX Super Res 的 deblur。上游也有这个选项，但只作用于被放大的窗口，且默认不做 deblur；本分支作用于所有窗口，deblur 默认为 `low`。仅适用于本构建能加载的 LTX 权重（明文 safetensors，而非加密的发布版权重）。参见 [docs/en/changes_vs_upstream.md §3.3](docs/en/changes_vs_upstream.md#33-sharpening-ltx-windows---secondary-restoration-rtx-super-res)。
> - **用 SwiftVR / RelayVSR 重绘 LTX 窗口**（LTX 模型 + `--secondary-restoration swiftvr-inline` / `swiftvr-distill` / `relayvsr`，仅 CLI）：在 LTX 的合成阶段把每个窗口以 2 倍重绘。它在 LTX transformer 离开 GPU 之后运行，因此完整的 SwiftVR 模型和 RelayVSR 在 512 px 画布下都能放进 16 GB 显卡。这类任务在未指定 `--ltx-auto-split` 时会自动将其关闭。参见 [docs/en/changes_vs_upstream.md §3.4](docs/en/changes_vs_upstream.md#34-secondary-restorers-that-redraw-ltx-windows-swiftvr-inline--swiftvr-distill--relayvsr)。
> - **训练自己的 LTX 模型**（`scripts/ltx_lora_training/`）：把公开的 LTX-2.3 检查点（例如 Sulphur-2-base）转换成 jasna 的 LTX 文件格式，并用 Musubi Tuner 的 LTX-2 分支在马赛克/原图窗口对上训练 IC-LoRA，使 LTX 路径能在本构建可加载的模型上运行。它能修复马赛克，但比发布版模型更柔。参见 [docs/en/ltx_lora_training.md](docs/en/ltx_lora_training.md)。
> - **kukkiri 的 LTX 权重**（`scripts/ltx_lora_training/convert_kukkiri_ltx.py`）：把 [kukkiri](https://github.com/treehog2/kukkiri) 以明文公开的马赛克修复用 LTX-2.5 权重转换成 LTX 路径可加载的模型文件夹（`--restoration-model-name ltx --restoration-model-path <文件夹>`）。权重不包含在 jasna 中。加上 `--ltx-full-frame`（仅 CLI）时不检测马赛克，按原分辨率修复整个画面（已在 16 GB 显卡上确认到 1080p）。参见 [docs/en/ltx_kukkiri.md](docs/en/ltx_kukkiri.md)。
> - **帧生成**：在上游的 2x 之外，增加 `--frame-generation` 4x、与 RTX Video Frame Generation 并列的 RIFE 后端，以及 RTX 质量模式。参见 [docs/en/frame_generation.md](docs/en/frame_generation.md)。
> - **用 SwiftVR / RelayVSR 做整帧放大**（`--upscale swiftvr` / `relayvsr`，仅 CLI）：与上游的放大模型并列使用。配合上游的 `--restoration-model-name none`，也可用于已修复的视频。LTX 模型与 RelayVSR 组合时，可用 `--upscale-order before` 先放大再修复。若 RelayVSR 的 checkout 支持，则以 INT8 设置运行（`--relayvsr-fast`，默认 `auto`；更快，输出略有不同）。参见 [docs/en/worker_upscale.md](docs/en/worker_upscale.md)。
> - **在 Windows on ARM 上从源码运行**（来自用户的 pull request，本分支未在实机上验证）：用于切换检测和 LTX kernel 的环境变量（需手动开启），以及仅在 Windows on ARM 上生效的 kernel 配置。x64 上的默认行为除 LTX 模型文件的读取方式外均不变：在 Windows 上（x64 和 ARM 均如此），读取模型文件时不再使用内存映射，以避免加载期间内存占用骤增。参见 [docs/en/changes_vs_upstream.md §9](docs/en/changes_vs_upstream.md#9-windows-on-arm)（英文）。
>
> **从 `0.13.1+modi` 更新？** 本分支的功能和选项都没有移除，用 `git pull` 的 fast-forward 即可更新。同一条命令的变化有：LTX 的输出（轨迹分开或合并处加入了淡入淡出），以及 `0.13.1+modi` 保存的 LTX 进度无法继续（见[变更说明的附录 E](docs/en/changes_vs_upstream.md#appendix-e-changes-since-0131modi)，英文）。更新步骤见构建指南第 9 节（[Linux](docs/en/building_linux.md#9-updating-from-0131modi)、[Windows](docs/en/building_windows.md#9-updating-from-0131modi)，英文）。如果从 `0.13.0+modi` 更新，请同时阅读第 9.6 节和[附录 D](docs/en/changes_vs_upstream.md#appendix-d-changes-since-0130modi)（英文）。如果从 `0.12.4+modi` 或更早的版本更新，请先阅读[附录 C](docs/en/changes_vs_upstream.md#appendix-c-consolidation-since-0124modi)（英文）：其中列出 `0.13.0+modi` 移除的功能，以及如何停留在旧版本（标签 `modi-v0124-final`）。
>
> - **与上游的完整变更:** [docs/en/changes_vs_upstream.md](docs/en/changes_vs_upstream.md)（英文），按层级整理并附各功能的状态；各功能的指南见下方的[`+modi` 指南](#高级用法)。
> - **从源码运行。** 请按构建指南（[Linux](docs/en/building_linux.md)、[Windows](docs/en/building_windows.md)，英文）安装本分支；Windows 可用 `scripts/build_nuitka.py` 构建实验性的打包版本（[docs/en/frozen_build.md](docs/en/frozen_build.md)）。
> - **源码（本分支）:** [sh202603/jasna @ `modi`](https://github.com/sh202603/jasna/tree/modi)

## 要求

- **NVIDIA** GTX 16 系列 / RTX 20 系列或更新，并使用较新的驱动
  （Windows 610 或更新，Linux 580 或更新）。GTX 10 系列及更旧的显卡无法使用。
- **NVIDIA DGX Spark**（GB10，Ubuntu 24.04）请下载 `linux-arm64-nvidia`。
  Spark 不支持 RTX 超分辨率和帧生成。
- **AMD** Radeon RX 6000 或更新（实验性）。已测试 RX 7000/9000；
  RX 6000 未测试。
- 本地磁盘上的一个文件夹，路径中不能有中文、日文、带重音的字母或其他非英文字符。

<details>
<summary>更多细节</summary>

- NVIDIA：你的 GPU 在 NVIDIA 的 [GPU 表格](https://developer.nvidia.com/cuda/gpus)
  中需要计算能力 7.5 或更高。A100、H100、B200 等数据中心 GPU 无法使用。
- AMD：见下表。支持 UNet 4x 二次修复。
- CPU：需要支持 AES 指令（AES-NI）。近十年的 CPU 基本都支持。在虚拟机中，请把 CPU 类型
  设为 `host`。
- 磁盘格式：Windows 用 NTFS；Linux 用 ext4、Btrfs、XFS 或 ZFS。不支持网络磁盘。请使用
  固态硬盘（SSD）；在机械硬盘（HDD）上 Jasna 启动和加载模型都很慢。
- LTX 支持 NVIDIA GTX 16 系列（非常慢）、RTX、DGX Spark 和 AMD Radeon RX 7000/9000。
  AMD 核显尚未测试。至少需要 6 GB 显存和 16 GB 内存。Linux 上需要 5.8 或更新的内核。
  WSL2 下的 LTX 仅对 NVIDIA 显卡提供实验性支持。见
  [LTX 需要什么](docs/zh/models.md#ltx-需要什么)。

| AMD 显卡 | Jasna | LTX |
| --- | --- | --- |
| Radeon RX 9060/9070、Radeon AI PRO R9700 | 支持 | 支持（Windows 为测试版） |
| Radeon RX 7600–7900、Radeon PRO W7000 | 支持 | 支持（Windows 为测试版） |
| Radeon 740M/760M/780M/880M/890M、Ryzen AI Max（8050S/8060S） | 支持（未测试） | 支持（未测试） |
| Radeon RX 6000、Radeon PRO W6000 | 支持（未测试） | 不支持 |
| Radeon 610M/660M/680M/820M/840M/860M | 支持（未测试） | 不支持 |
| Radeon RX 5000、Radeon PRO W5000、RX Vega、RX 500 及更早 | 不支持 | 不支持 |

</details>

## 快速开始

1. 根据操作系统和显卡型号[下载 Jasna](https://github.com/Kruk2/jasna/releases/latest)，将**所有分卷**放在同一个文件夹里。
2. 在 Windows 上用 7-Zip 打开 `.7z.001`，解压到新的空文件夹，例如 `C:\Jasna`。
   如果使用 [AMD 显卡或 Linux](docs/zh/gui.md#amd-和-linux-设置)，请先查看额外的设置步骤。
3. 在 Windows 上双击 `jasna.exe`。添加视频，保留默认的 **BasicVSR++**，点击 **▶**。
4. 输出文件 `Sample 1_restored.mp4` 会保存在 `Sample 1.mp4` 旁边。

**首次处理较慢。** NVIDIA 显卡首次准备模型需要 15–60 分钟，期间请关闭其他使用显卡的应用。AMD 显卡只有首次使用 UNet 4x 时需要准备。

已在使用 Jasna？请查看[更新方法](docs/zh/gui.md#更新)。

## 选择模型

- **BasicVSR++** 免费、速度快，建议先试用它。
- **LTX** 细节更多，但耗时更长。支持者可以用它修复全部马赛克，也可以只修复较大的马赛克。
  建议先用 [**v2 标准画质**](docs/zh/models.md#ltx-选项)。
- **试用模式** 可以免费测试 LTX 的速度，不会修复视频。

[比较模型和处理时间](docs/zh/models.md#需要多长时间) · [LTX 需要什么](docs/zh/models.md#ltx-需要什么)

## Jasna 能做什么

- [手动选择修复区间](docs/zh/segments.md)、[只扫描所选区间](docs/zh/segments.md#马赛克扫描)，或[自动查找有马赛克的场景](docs/zh/segments.md#只修复有马赛克的场景)。
  长时间没有马赛克的片段可以直接复制，保留原始画质。
- 用 `--scan-output` [将马赛克出现的时间和边界框导出为 JSON](docs/zh/cli.md#只查找马赛克不修复)，用 `--scan-interval` 设置检查间隔。
- [将视频加入队列](docs/zh/gui.md#队列)，为每个视频选择预设。每个预设都可以保存自己的[文件名模板](docs/zh/gui.md#输出设置)。
- 处理较长的 LTX 任务时，可以[暂停后继续](docs/zh/models.md#暂停与继续)。处理整个视频时，如果在第 4 步暂停，继续时会重做第 4 步。
- [放大、锐化或调色](docs/zh/advanced_processing.md)，也可以跳过马赛克修复。
- 使用 RTX 40 或 50 系列显卡[将帧率加倍](docs/zh/gui.md#补帧)，让动作更流畅。
- 修复 [VR180 视频](docs/zh/vr180.md)和[静态图片](docs/zh/models.md#静态图片修复sd-15)。
- 在[应用](docs/zh/gui.md)或[浏览器](docs/zh/streaming.md)中边修复边观看。

## 帮助和社区

- [应用指南](docs/zh/gui.md)：队列、预设、输出文件名、视频播放器和激活。
- 遇到问题？点击应用底部的**日志**，再点击**导出**保存日志文件。求助时请附上它。

## 支持本项目

Jasna 是免费的。你的支持用于训练新模型，主要是租用 GPU。支持者会获得支持者模型的
许可证码：

| 支持 | 模型 |
| --- | --- |
| 累计 **15 美元**（Ko-fi：**14 欧元**）或以上 | **UNet 4x**：让修复区域更清晰。<br>**SD 1.5**：用于静态图片的实验性模型。 |
| **25 美元**（Ko-fi：**23 欧元**） | **UNet 4x** 和 **SD 1.5**，再加上<br>**LTX**：比 BasicVSR++ 慢很多，但细节更多。包含这个 LTX 模型以后的更新。 |

**截至 2026 年 10 月 14 日（含当天）**累计支持 **15 美元或以上**的支持者可免费获得 LTX。

**选择 LTX 之前：**

- 在你的电脑上用**试用模式（速度测试）**运行 LTX。它是免费的，可以看出你的 GPU 能否运行 LTX、
  需要多长时间。视频不会被修复。见
  [LTX 需要什么](docs/zh/models.md#ltx-需要什么)。

### 在哪里支持

许可证码**只**能从这里获得：

- [Ko-fi](https://ko-fi.com/kruk2)
- [Unifans](https://app.unifans.io/c/kruk2)
- 中国用户：[闲鱼 (Xianyu)](#在闲鱼购买)，见下文

#### 在闲鱼购买

国内用户可以直接在闲鱼购买，得到的许可证码和其他渠道一样。闲鱼使用单独的人民币本地价格，以商品页面为准。

1. 用闲鱼 App 扫描下面的二维码，会打开卖家的闲鱼主页，在主页上购买。
2. 下单后，卖家会发给你**许可证码**。
3. 按照下面的[如何激活](#如何激活)在 Jasna 中激活。

<img width="200" alt="闲鱼卖家二维码" src="assets/xianyu-qr.png" />

扫不了码？在手机上打开卖家的闲鱼链接：https://m.tb.cn/h.js9k53E?tk=Zd5w68GQLvi

只有这个闲鱼卖家是官方的。闲鱼上其他卖 Jasna 的人都不是官方卖家。

其他出售 Jasna、许可证码或修改版文件的人都是骗子：他们的密钥无法使用，他们的文件
可能在你的电脑上运行隐藏代码。请只从 GitHub 下载 Jasna。

### 如何激活

1. 在上面的任一页面支持。你会收到一个**许可证码**。
2. 在 Jasna 中打开**激活 Jasna**，输入许可证码，选择**我的电脑**或**租用或共用的电脑**，点击**激活**。

一个许可证码可**同时在 3 台设备上**使用。在你自己的、有 TPM 2.0 安全芯片的电脑上
（大多数 Windows 11 电脑），之后 Jasna 可以离线使用。其他情况下，使用支持者模型时需要联网。
详细说明和问题处理：[激活支持者模型](docs/zh/gui.md#激活支持者模型)。租用 GPU：见
[云 GPU](docs/zh/cloud.md)。

使用许可证码即表示你接受[支持者许可条款](SUPPORTER_TERMS.md)（英文）。

## 高级用法

- [应用指南](docs/zh/gui.md) · [模型和速度](docs/zh/models.md) · [显存与 GPU 占用](docs/zh/tuning.md)
- [区间编辑器](docs/zh/segments.md) · [VR180](docs/zh/vr180.md) · [视频与输出设置](docs/zh/advanced_processing.md)
- [命令行](docs/zh/cli.md) · [云 GPU](docs/zh/cloud.md) · [流媒体](docs/zh/streaming.md) · [基准测试](benchmarks/)
- [从源代码运行](docs/en/development.md)（英文）可使用免费的 BasicVSR++。支持者模型需要官方发行版。

**`+modi` 指南**（本分支的功能；仅有英文和日文版）：

- [与上游的变更](docs/en/changes_vs_upstream.md)：按层级列出 modi 的全部功能、状态、
  兼容矩阵、rebase 历史、自 `0.13.0+modi` 起的变化，以及自 `0.12.4+modi` 起移除的功能。
- [SwiftVR / SwiftVR distill](docs/en/swiftvr.md) 二级修复：外部扩散模型（仅 CLI）。
- [训练自己的 LTX 模型](docs/en/ltx_lora_training.md)：转换公开的 LTX-2.3 检查点，并为 jasna 的
  LTX 路径训练 IC-LoRA（已在 Linux 上验证）。
- [使用 kukkiri 的 LTX 权重](docs/en/ltx_kukkiri.md)：转换公开的马赛克修复用 LTX-2.5 权重，
  并在 jasna 的 LTX 路径上运行。
- [帧生成](docs/en/frame_generation.md)：`--frame-generation` 2x/4x、RIFE 与 RTX 后端。
- [用 SwiftVR / RelayVSR 做整帧放大](docs/en/worker_upscale.md)：`--upscale swiftvr` / `relayvsr`，
  也可用于已修复的视频。
- [在 Linux 上构建](docs/en/building_linux.md)、[在 Windows 上构建](docs/en/building_windows.md)、
  [Windows 打包版本](docs/en/frozen_build.md)：从源码安装与打包。
- [用于 Windows 构建指南的代理技能](scripts/agent_skills/README.md)：让 AI 编码代理按步骤执行
  Windows 构建指南的技能示例（英文版和日文版），可用于全新安装，也可用于更新。面向 `0.13.0+modi` 的版本，全新安装和更新均已在 Windows 上实际运行并确认（2026-12-06）；对于 `0.13.1+modi`，已在 Windows 上运行指南的更新步骤（2026-12-14），并在 PowerShell 5.1 和 7 下运行了 `preflight.ps1`，但尚未按技能完整执行。对于 `0.13.2+modi`，同样已在 Windows 上运行指南的更新步骤（2026-12-20），但尚未按技能完整执行。

## 许可证

Jasna 的公开应用程序源代码采用 AGPL-3.0。模型和捆绑依赖项保留各自的许可条款。
请参阅[许可与源代码范围](LICENSING.md)、
[模型声明](assets/THIRD_PARTY_MODELS.md)和
[发行版源代码对应表](RELEASE_SOURCES.md)。

## 致谢

- **Lada**：Jasna 受 Lada 启发，
  部分地方也基于 Lada。Jasna 使用的 `mosaic_restoration_1.2` 模型由 Lada 作者
  ladaapp 训练。
- **ZeLeFans**：感谢提供 VR 检测模型，以及对马赛克形状和 VR 投影的详细分析。
