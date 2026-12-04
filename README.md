# S5000 上的 Motus、OpenWAM 双机 ZeRO‑2/3 训练复现

在两台各 8 张摩尔线程 S5000 的服务器上，用同一模型、同一批输入和每卡 batch 8，分别跑 DeepSpeed ZeRO‑2 和 ZeRO‑3。每组运行 6 次优化器更新，其中前 2 步预热，后 4 步计时。包内提供训练适配、原始配置、固定采样顺序和验收命令。

## 1. 机器和软件

两台机器各暴露 8 张 S5000，显存约 80 GiB/卡。使用可互通的私网和 RDMA。容器内需要能运行 `mthreads-gmi`、`ip`、`ibv_devinfo` 和能解码 H.264 的 FFmpeg。Motus 的文本缓存由 CPU 生成，需预留内存和磁盘空间。

| 组件 | 实测版本或来源 |
| --- | --- |
| 宿主机 | VesselOS 2.0 LTS-SP2、驱动 `3.3.8-server`、MUSA runtime `4.3.8`、宿主机预检 MCCL `2.11.4` |
| 容器 | 摩尔线程 TrainingSuite `2.1.7`、MT Container Toolkit `2.2.0`。实测镜像 manifest 为 `sha256:dfd7c971305c8de799255a9afbfa50d865bf1d6f3ed7a030a6f8283f8f41cbd1` |
| 厂商 PyTorch 栈 | Python `3.10.12`、PyTorch `2.7.1.post1`、torch_musa `2.7.1.post1+b6d53a2`、TorchAda `0.1.90`、Accelerate `1.12.0`、DeepSpeed `0.19.3+3791c4da` |
| 厂商注意力 | 容器配套 `flash_attn 2.6.3`、`flash_attn_3 0.2.3`，保留 MUSA 构建 |
| 公共 Python 依赖 | NumPy `1.26.4`、OmegaConf `2.3.1`、Hydra Core `1.3.6`、einops `0.8.2`、Pillow `12.3.0`、PyYAML `6.0.3`、safetensors `0.8.0`、sentencepiece `0.2.2`、Diffusers `0.39.0` |
| Motus 独立环境 | Transformers `5.0.0rc0`、Hugging Face Hub `1.33.0`、tokenizers `0.22.2`、qwen-vl-utils `0.0.14` |
| OpenWAM 独立环境 | Transformers `5.19.0`、Hugging Face Hub `1.33.0`、tokenizers `0.23.3` |
| 预处理与读取 | h5py `3.16.0`、PyArrow `23.0.1`、ImageIO `2.37.4`、imageio-ffmpeg `0.6.0`、OpenCV `4.11.0.86`。Motus 可用原环境的 `decord 0.6.0` |

从厂商渠道取得上述镜像。在容器内，使用能导入厂商 PyTorch、DeepSpeed 和融合注意力的 Python 建两个环境。`requirements/` 给出了本轮使用的主要依赖版本。以下命令从预先准备好的本地 wheel 目录补齐依赖，保留容器里的设备后端。每个模型执行一次，后续命令使用相应环境。

```bash
MODEL=motus  # 或 openwam
WHEELS=/path/to/wheelhouse
python -m venv --system-site-packages ".venv-$MODEL"
source ".venv-$MODEL/bin/activate"
python -m pip install --no-index --find-links "$WHEELS" \
  -c requirements/musa-constraints.txt -r "requirements/$MODEL.txt"
```

源码 checkout 后由复现入口直接导入。OpenWAM 上游发布的安装依赖约束针对其默认后端，这里沿用表中的厂商 DeepSpeed。

包内 `tools/backend_entry.py` 应用运行时 MUSA 适配，包括时间或位置编号的 FP64 操作、Motus 显式 FP32 运算与融合注意力接口、GPU 标识读取。本轮使用 2,500 万元素的通信分桶配置，启动时加载 `tools/allgather_buckets.py` 对 ZeRO‑1/2 的优化器权重集合分桶。每组保持 BF16 模型计算、FP32 AdamW 主权重和优化器状态、无 offload。实际参数写入运行输出 `engine_audit_r*.json`，原始参数也列在 `reference.json`。

## 2. 代码和公开数据

| 模型 | 固定源码 | 数据和切分 |
| --- | --- | --- |
| Motus | [Motus `88f6fe3`](https://github.com/thu-ml/Motus/tree/88f6fe30c62af033874b0a2e48ad1cbdaf12cfdf) | [RoboTwin 2.0](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/tree/3dc3b798668feb99ac61cc9086d84cbcc3d79186)。取 `adjust_bottle`、`handover_block`、`blocks_ranking_rgb` 三个任务的 `aloha-agilex_clean_50.zip`，原编号排序后各取前 5 个完整 HDF5 和对应 instruction JSON。调用原生转换器输出 30 FPS 视频、关节状态和任务描述。用随机初始化的 UMT5（种子 1236）生成 15 份文本缓存。 |
| OpenWAM | [OpenWAM `4d7f642`](https://github.com/OpenWAM-Official/OpenWAM/tree/4d7f642b841913ea3c176010b692b1de3d5ef180) | [RoboDojo 原生 HDF5](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/cefcfbbf2497103fe46b99039dbd381976fe4a42)。取 `build_tower`、`classify_objects`、`cover_blocks` 各自 `arx_x5/data/episode_0000001.hdf5` 至 `episode_0000005.hdf5`，共 15 个完整 episode，沿用原版训练 reader 和公开归一化统计。 |

完整文件名、公开仓库固定提交和文件校验值在 `manifests/datasets.json`。构造模型需要的配置、tokenizer 与归一化统计用 `manifests/model-files.json` 定位。训练模型按原配置和种子随机初始化。两组使用同一份训练采样计划，固定每个 rank 的 episode、窗口编号和随机种子。Motus 的视频输入为 8 帧、384×320。OpenWAM 的配置为 `num_frames: 33`、`video_stride: 4`、384×320，具体相机布局见 `cases/openwam/data_config.yaml`。

在准备数据的节点解压包，进入包目录并启用对应模型的 Python 环境。`sources` 可离线列出 URL 与落盘路径。`fetch` 和 `checkout` 是显式下载命令，分别使用对应公开仓库的固定提交。也可以按 `sources` 列出的路径放入已有本地文件和 Git checkout，再执行 `data`。

```bash
MODEL=motus  # 或 openwam
python prepare.py sources "$MODEL"
python prepare.py fetch "$MODEL"
python prepare.py checkout "$MODEL"
python prepare.py data "$MODEL"
```

准备完两个模型后，把整个包目录连同 `raw/`、`datasets/`、`runtime/` 复制到两节点。OpenWAM 的 `datasets/openwam` 是指向 `raw/` 的相对链接，复制时保留该结构。两节点使用相同的目录路径，便于比较实际样本记录。训练入口在离线模式运行。每组开始前可以离线检查采样计划。

```bash
python repro.py run motus --stage 2 --dry-run
python repro.py run motus --stage 3 --dry-run
```

同一模型的两个命令应输出相同的 `replay_digest`。

## 3. 双机短测

先测一个模型。两台机器进入同一路径下的包目录，激活对应模型环境。分别填 `NODE_RANK=0` 和 `NODE_RANK=1`，使用相同的 `MASTER`。先一起跑完 ZeRO‑2，再一起跑 ZeRO‑3。切换模型时使用其独立环境。

```bash
set -e
MODEL=motus                 # 或 openwam
NODE_RANK=0                 # 第二台填 1
MASTER=<RANK0_PRIVATE_IP>    # 替换为 rank 0 的私网地址
IFACE=bond0                 # 本节点私网网口
for STAGE in 2 3; do
  python repro.py run "$MODEL" --stage "$STAGE" --rank "$NODE_RANK" \
    --master "$MASTER" --interface "$IFACE" --port "$((29620 + STAGE))" \
    --output "out/$MODEL/z$STAGE/node$NODE_RANK"
done
```

默认 RDMA 设备为 `mlx5_gdr_0` 至 `mlx5_gdr_7`、GID 3，机器的映射有差异时，两边分别通过 `--hca` 和 `--gid-index` 填写实际值。入口读取 `mthreads-gmi` 的 GPU UUID。如果容器不支持该查询，可从宿主机取得真实的本地编号与 UUID，存成 JSON 对象 `{"0": "<GPU0 的 UUID>", ..., "7": "<GPU7 的 UUID>"}`，删去示意省略号并填满 8 项。通过 `--gpu-ids` 指定该文件。所有训练日志在本次 `--output` 目录下。

## 4. 验收与参考结果

将第二台的 `node1` 输出目录复制到第一台同一模型和阶段的目录下。按节点顺序传给比较脚本。

```bash
MODEL=motus
python repro.py compare "$MODEL" \
  --zero2 "out/$MODEL/z2/node0" "out/$MODEL/z2/node1" \
  --zero3 "out/$MODEL/z3/node0" "out/$MODEL/z3/node1"
```

脚本核对 16 张物理卡、真实分片组、ZeRO 阶段、有效 DeepSpeed 配置、实际训练样本与帧、6 次更新、有限 loss、跨机 GDRDMA 和采样数据。指标取每个采样步的最慢 rank 耗时，对四个耗时取中位数，再除以每卡 batch 8，得到 GPU秒/样本。

| 模型 | ZeRO‑2（GPU秒/样本） | ZeRO‑3（GPU秒/样本） | 同 batch 切到 ZeRO‑2 的耗时降幅 |
| --- | ---: | ---: | ---: |
| OpenWAM | 0.2541 | 0.4215 | 39.7% |

这些是原双机实测值，各步最慢 rank 的原始计时见 `reference.json`。复现关注固定 batch 下两个阶段的相对结果；v2.2.2 镜像上的 3 次重复复测见第 5 节。

## 5. 双机 16 卡 3 次重复（v2.2.2 镜像）

在 v2.2.2 镜像（torch 2.9.0 / DeepSpeed 0.19.3+f2f11ddb）上，双机 16 卡、每卡 batch 8、2 步预热 + 4 步计时、无 offload、未开 profiler，ZeRO-3 与 ZeRO-2 各自**独立启动 3 次**。指标为每次启动的最慢 rank P50 步时：每个计时步取 16 个 rank 中最慢的耗时，再对 4 个计时步取中位数。

| 阶段 | 第 1 次 | 第 2 次 | 第 3 次 | 均值 | 标准差 | 极差 | 均值（GPU秒/样本） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ZeRO-2 | 1972.730 ms | 1984.522 ms | 1987.448 ms | **1981.566 ms** | 7.791 ms（0.39%） | 14.718 ms | 0.247696 |
| ZeRO-3 | 2945.090 ms | 3004.529 ms | 3007.628 ms | **2985.749 ms** | 35.246 ms（1.18%） | 62.539 ms | 0.373219 |

按均值计，ZeRO-3 / ZeRO-2 = **1.507 倍**，切 ZeRO-2 降 **33.6%**。

说明：

- 每次启动都重新拉起 16 个 rank，使用同一回放计划、同一 batch、同一 2/4 窗口；
- ZeRO-2 第 2 次运行因设备侧 assert 中止，重跑后完成，表中为 3 次成功运行；
- 每次运行的实际软件版本写入该次输出目录的 `stack_versions.json`；这是 v2.2.2 栈的复测值，与第 4 节参考表（原栈）不是同一软件栈，不能直接混用。

### 与 PRO 5000 的 ZeRO-3 对照

PRO 5000 的数来自客户提供的历史记录（16 卡、20 步预热 + 20 步计时），本仓库没有复测它；S5000 两次都是 16 卡、2 步预热 + 4 步计时。

| 环境 | 卡数 | 预热/计时 | ZeRO-3 P50（秒/步） | GPU秒/样本 | 相对 PRO 5000 |
| --- | --- | --- | ---: | ---: | ---: |
| S5000，本仓库 v2.2.2 复测（3 次均值） | 16 | 2/4 | 2.9857 | 0.3732 | 1.41× |
| S5000，原参考记录 | 16 | 2/4 | 3.3721 | 0.4215 | 1.60× |
| PRO 5000，客户提供的历史记录 | 16 | 20/20 | 2.1112 | 0.2639 | 1.00× |

两点限制：

- 预热/计时窗口不一致（2/4 对 20/20），上表比值只能看量级，不能直接作为验收基线；要闭环必须两端用同一窗口、各至少 3 次独立启动；
- 现有记录里没有 PRO 5000 的 ZeRO-2 数，所以跨平台只对 ZeRO-3 做对照，S5000 的 ZeRO-2 只与自己的 ZeRO-3 比。

## 6. 采集通信时间轴

需要定位机制时，单独重跑第三节的命令，为两端追加 `--profile` 并换到新输出目录，例如 `out-profile/$MODEL/z$STAGE/node$NODE_RANK`。rank 0 会采一轮更新，输出 `diagnostic_trace_r0.json`。在每个阶段的 `node0` 上运行 `python trace_report.py <该阶段的 diagnostic_trace_r0.json>`。

| 模型 | ZeRO‑3 → ZeRO‑2 的 AllGather kernel 数 | ZeRO‑3 → ZeRO‑2 的未被计算覆盖通信时间 |
| --- | ---: | ---: |
| OpenWAM | 1,526 → 241 | 约 524 → 318 ms |

时间轴反映单 rank 的单步机制。训练成绩使用第四节未开启 profiler 的运行。两组对照可以验证变更分片方式后重复取权重和通信暴露时间的变化。同配 ZeRO‑3 下 S5000 与其他平台的底层差异需要另外做受控实验。
