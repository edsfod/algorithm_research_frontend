# 复现步骤

本文说明如何在一台 Linux GPU 服务器上从零复现表 1。按工作量分三档：

| 档 | 内容 | GPU 时间（单卡 RTX 3090 级） |
|---|---|---|
| 一 | 安装、正确性检查（kNN-VC 与官方实现逐数一致，原始语音的 EER、WER 与 VPC 2024 官方数字一致）、各类任务测速 | 约 1–2 h（另有约 1 h 下载） |
| 二 | 用网盘里的权重，只做匿名化和评测，复现其中一个或几个系统 | 每个系统约 7–20 h |
| 三 | 全部系统，包括训练 WavLM 转换模型 | 约 200–300 h，可多卡并行 |

各步都可以中断后重跑：匿名化按句续跑，训练从最近的检查点续训，安装脚本跳过已完成的步骤。

## 0. 需要什么

- **系统：** Ubuntu 22.04，root 权限，NVIDIA 驱动支持 CUDA 11.8 及以上。
- **GPU：** 显存 12 GB 以上；训练 WavLM 转换模型（第 6 节）需要 24 GB。
- **磁盘：** 工作目录所在的盘至少 350 GB，读写不低于 200 MB/s（安装脚本会先测，低于这个速度就停下：攻击者说话人模型的训练要反复读取几十 GB 的音频，慢盘上一次要多花数小时）。
- **网络：** 能访问 Hugging Face（或镜像 `https://hf-mirror.com`）、PyTorch 与 conda 的软件源；GitHub 访问不畅时见第 1 节的 `GH_ASSETS`。
- **账号：** 一个已接受 [ProgramComputer/voxceleb](https://huggingface.co/datasets/ProgramComputer/voxceleb) 使用条款的 Hugging Face 账号（VoxCeleb1 用作 kNN-VC 的目标说话人池）。

下文约定 `W` 为工作目录（例如 `/root/a082`），`R=$W/vpc2024` 为 VPC 2024 评测框架的目录（由第 1 节安装脚本创建）。除前端外，所有命令均先进入算法目录并设置环境变量：

```bash
cd algorithms/group_a082_voice_anonymization
export W=/root/a082
export R="$W/vpc2024"
```

> **注意（批处理编排脚本定位与标记依赖）：** `scripts/batch_queue.py`、`scripts/guard.sh`、`scripts/lanes.sh` 是针对按时计费 GPU 租赁实例设计的实验编排工具，常规手动复现无需运行。两个脚本（`batch_queue.py` 与 `guard.sh`）默认均不自动关机：`batch_queue.py` 可通过 `--auto-shutdown` 或环境变量 `AUTO_SHUTDOWN=1` 显式启用，`guard.sh` 通过环境变量 `AUTO_SHUTDOWN=1` 启用；存在 `$W/no_shutdown` 文件时均禁用自动关机。在共享服务器或未获关机授权的机器上禁止开启自动关机。此外，`batch_queue.py` 部分任务依赖 `$W/done/pool.done` 等完成标记（由 `lanes.sh` 创建，手动构建目标池不会自动生成），不能未经检查直接衔接手动复现流程。推荐直接按照本文后续章节的手动流程执行。

## 1. 安装（约 1 h，大部分时间在下载）

先配置 Hugging Face 凭据（已完成 Hugging Face 登录的用户可跳过以下三行交互式读取命令），再在独立的 Bash 会话中运行安装脚本并激活评测框架环境（脚本内部 `source env.sh` 只在子进程生效）。任一步失败时脚本会立即退出，确认安装与环境自检全部成功后再继续第 2 节的正确性检查：

```bash
# 已完成 Hugging Face 登录的用户可跳过以下三行
read -rsp "Hugging Face Token: " HF_TOKEN
echo
export HF_TOKEN

set -o pipefail

HF_ENDPOINT=https://hf-mirror.com \
  bash scripts/cloud_setup.sh "$W" 2>&1 | tee setup.log || exit 1

cd "$R" && source env.sh && cd - || exit 1

python -c "import torch, a082; print(torch.__version__)" || exit 1
```

脚本依次：测磁盘速度；在后台并行下载 LibriSpeech train-clean-360（核对 OpenSLR 公布的 md5）与 VoxCeleb1；从官方仓库取 VPC 2024 评测框架（固定到提交 `0ef5506`）并建环境；安装本项目、Whisper 和 Piper；按官方清单重建 libri_dev / libri_test 并逐句核对时长；准备评测框架的预训练模型、kNN-VC 的 WavLM 与 HiFi-GAN 权重、Piper 音色；准备 IEMOCAP。最后打印 `setup done`。

与评测框架原安装脚本不同的两处（不影响结果，否则装不上或跑不了）：

- PyTorch 用同一版本 2.0.1 的 CUDA 11.8 构建：CUDA 11.7 构建在 RTX 40 系显卡上调用 cuFFT 会报 `CUFFT_INTERNAL_ERROR`；
- 框架的依赖只写了版本下限，直接安装会装上 2026 年的大版本（NumPy 2、pandas 3、transformers 5）而无法运行，脚本把它们固定在 2024 年的版本（见脚本中的 `PINS`）。

可选的环境变量（详见脚本开头）：服务器访问 GitHub 很慢时，可以在别处下载脚本列出的几个文件，放进一个目录，用 `GH_ASSETS=<目录>` 指定；服务器上有平台预设的代理而它很慢时，用 `PROXY=off`；用 `DEMO_DATA=skip` 跳过 LibriTTS-R（网页演示的目标池改用 LibriSpeech test-clean，它随评测数据下载，所以一般可以跳过）。

## 2. 正确性检查与测速（约 1–1.5 h）

```bash
bash scripts/first_checks.sh "$W"           # 汇总在 $W/logs/first_checks.txt
```

测速前会清除上次中断留下的专用测速音频、转写、临时目标池链接和 WavLM 测速检查点，清理失败时停止。正式实验的断点和目标池缓存保留。同一个工作目录请勿并发运行两次测速。

| 检查 | 通过的标准 |
|---|---|
| kNN-VC 与官方实现（bshall/knn-vc）对同一句话的输出 | 退出码 0：特征与波形的最大差都不超过 1e-3 |
| 原始语音（表 1 第 0 行）走官方评测 | EER 10.511 / 0.931 / 8.761 / 0.418（libri dev 女、男，test 女、男），WER 1.807 / 1.844（dev、test），每个数与官方相差不超过 0.05 |
| 测速 | kNN-VC、级联的实时倍数，WavLM 转换模型训练的每秒步数与显存峰值 |

第二项对不上，说明重建的评测数据或环境有问题，后面的结果都不可信，要先查清楚。

另可运行单元测试（几十秒，不需要 GPU）：`pytest -q tests`。

## 3. kNN-VC 目标池（约 1–2 h）

```bash
python -m a082.knnvc.pool scan-voxceleb $W/corpora/voxceleb1/wav $W/pool_vox1.json
python -m a082.knnvc.pool build $W/pool_vox1.json $W/cache/pool_vox1
```

每个说话人生成一个 `.pt`（WavLM 第 6 层特征）和一个 `.frames` 文件；不足 5 分钟有效语音的说话人在使用时被排除。多卡时每张卡运行一个 `--shard i/n`，全部完成后再开始匿名化。

## 4. kNN-VC 系统（表 1 第 1–3 行）与级联系统（第 4 行）

```bash
python scripts/calibrate_noise.py --vpc-root $R --pool $W/cache/pool_vox1    # 粗扫位置与幅度（约 0.5 h）
python scripts/calibrate_noise.py --vpc-root $R --pool $W/cache/pool_vox1 --n 200 --combos matching:16,matching:18,matching:20
for s in knn1 knn2 knn3 knn1m; do
  python -m a082.knnvc.anonymize --config configs/$s.yaml --pool $W/cache/pool_vox1 --vpc-root $R --sets all
  python -m a082.eval.vpc run --vpc-root $R --suffix _$s
done
python -m a082.cascade.anonymize --vpc-root $R --piper-model $W/cache/piper/en_US-libritts_r-medium.onnx \
       --transcripts $W/transcripts --sets all
python -m a082.eval.vpc run --vpc-root $R --suffix _tts
```

`calibrate_noise.py` 打印各组参数在 dev 集上的 WER（不会自动改写 YAML）；`configs/knn3.yaml` 默认已写入经 200 句 dev 细扫标定后的最优值（`where: matching, delta: 18.0`）。注意匿名化按已存在的 `.wav` 断点续跑：如果复用旧工作目录中已生成过其他 $\delta$ 的 `_knn3` 目录，请先清空该目录或改用新后缀后再跑。`knn1m` 是我们加的变体（多集合池化），论文没有对应数字。每个系统的匿名化约 4–10 h（级联 15–30 h），评测约 3–11 h，其中大部分是在匿名化后的 train-clean-360 上重新训练攻击者的说话人验证模型。

**多卡并行：** 匿名化加 `--shard i/n`，每卡一个进程，全部完成后再用 `--finalize-only` 运行一次；评测要同时跑几个时，每个加 `--workspace auto` 并用 `CUDA_VISIBLE_DEVICES` 各占一张卡（每次评测在独立的框架副本里运行，结束后把结果移回 `$R/exp`）。

## 5. 混合系统（表 1 的三个混合比例与图 4）

```bash
python -m a082.admix --vpc-root $R --p 0.2 0.325 0.4 0.1 0.15 0.25 0.3 0.35 0.5
for p in 0p2 0p325 0p4 0p1 0p15 0p25 0p3 0p35 0p5; do
  python -m a082.eval.vpc run --vpc-root $R --suffix _mix$p
done
```

混合系统直接链接第 1 行和第 4 行的输出，不重新匿名化；每个比例重训一次攻击者模型。

## 6. WavLM 转换模型（表 1 第 5–8 行）

**用网盘里的权重（第二档）：** 把 `wc5.pt`–`wc8.pt` 放进 `$W/wc/`，然后

```bash
for v in 5 6 7 8; do
  python -m a082.wavlm_conv.train infer --ckpt $W/wc/wc$v.pt --suffix _wc$v --vpc-root $R --sets all
  python -m a082.eval.vpc run --vpc-root $R --suffix _wc$v
done
```

**从头训练（第三档，约 25 h）：**

```bash
python -m a082.wavlm_conv.train prepare-target --manifest $W/pool_vox1.json --pool $W/cache/pool_vox1 --out $W/wc/target.pt
python -m a082.wavlm_conv.train pretrain-spk --vpc-root $R --out $W/wc/spk.pt
python -m a082.wavlm_conv.train train --config configs/wc5.yaml --vpc-root $R --target $W/wc/target.pt \
       --manifest $W/pool_vox1.json --out $W/wc/wc5 --amp
for v in 6 7 8; do
  python -m a082.wavlm_conv.train train --config configs/wc$v.yaml --vpc-root $R --target $W/wc/target.pt \
         --manifest $W/pool_vox1.json --spk $W/wc/spk.pt --init $W/wc/wc5/last.pt --out $W/wc/wc$v --amp
done
```

`--amp` 用 fp16 混合精度（说话人分类器保持 fp32），速度约为 fp32 的 2.4 倍；表 1 第 6–8 行的模型都是这样训练的。第 6–8 行的配置里有 `schedule_offset: 100000`，学习率调度接着第 5 行的第 100k 步走、不重新预热；不要去掉这一项，否则峰值学习率会高出 2–5 倍，结果与表 1 不同。训练每 5000 步保存一次 `last.pt`，中断后用同一条命令续训。训练完成后按上面的 `infer` 与评测命令运行（`--ckpt $W/wc/wc$v/last.pt`）。

## 7. 扩展实验

### 7.1 系统分类器、分离攻击与按测试句来源拆分 EER（`_mix0p4`）

```bash
# 1. 训练并评测区分 kNN-VC 与级联输出的分类器
python -m a082.bonus.sysclf train --vpc-root "$R"
python -m a082.bonus.sysclf eval --vpc-root "$R" --sets eval --json "$W/bonus/sysclf_eval.json"

# 2. 按预测标签与真实标签拆分 _mix0p4 训练集，并分别重训攻击者 ASV
python -m a082.bonus.sysclf split --vpc-root "$R" --mix-suffix _mix0p4 --p 0.4
for subset in pred_knn pred_tts true_knn true_tts; do
  python -m a082.bonus.attack train --vpc-root "$R" --mix-suffix _mix0p4 --subset "$subset"
done

# 3. 按测试句来源拆分 EER（后两项用于同时计算 routed_true）
python -m a082.bonus.attack analyse --vpc-root "$R" --mix-suffix _mix0p4 \
  --labels work/bonus/labels/mix0p4 \
  --models single=exp/asv_anon_mix0p4 \
           knn=exp/asv_anon_mix0p4__pred_knn \
           tts=exp/asv_anon_mix0p4__pred_tts \
           true_knn=exp/asv_anon_mix0p4__true_knn \
           true_tts=exp/asv_anon_mix0p4__true_tts \
  --json "$W/bonus/attack_mix0p4.json"
```

### 7.2 改进 A：级联输出再经 kNN-VC（`_mixA0p4`）

```bash
# 1. 生成 _ttsknn 与 _mixA0p4 并走官方评测
python -m a082.knnvc.anonymize --config configs/ttsknn.yaml --source-suffix _tts \
  --pool "$W/cache/pool_vox1" --vpc-root "$R" --sets all
python -m a082.admix --vpc-root "$R" --tts-suffix _ttsknn --out-suffix _mixA0p4 --p 0.4
python -m a082.eval.vpc run --vpc-root "$R" --suffix _mixA0p4

# 2. 未重训旧分类器检测（同时生成 true_knn / true_tts 训练集子集）
python -m a082.bonus.sysclf split --vpc-root "$R" --mix-suffix _mixA0p4 --p 0.4

# 3. 知情攻击者重训分类器并执行分离攻击
python -m a082.bonus.sysclf train --vpc-root "$R" --knn-suffix _knn1 --tts-suffix _ttsknn \
  --out "$W/bonus/sysclf_A.pt"
python -m a082.bonus.sysclf eval --vpc-root "$R" --model "$W/bonus/sysclf_A.pt" \
  --sets eval --json "$W/bonus/sysclf_A_eval.json"
python -m a082.bonus.sysclf split --vpc-root "$R" --model "$W/bonus/sysclf_A.pt" \
  --mix-suffix _mixA0p4 --p 0.4 --name predA --no-true
for subset in predA_knn predA_tts true_knn true_tts; do
  python -m a082.bonus.attack train --vpc-root "$R" --mix-suffix _mixA0p4 --subset "$subset"
done
python -m a082.bonus.attack analyse --vpc-root "$R" --mix-suffix _mixA0p4 \
  --labels work/bonus/labels/mixA0p4_predA \
  --models single=exp/asv_anon_mixA0p4 \
           knn=exp/asv_anon_mixA0p4__predA_knn \
           tts=exp/asv_anon_mixA0p4__predA_tts \
           true_knn=exp/asv_anon_mixA0p4__true_knn \
           true_tts=exp/asv_anon_mixA0p4__true_tts \
  --json "$W/bonus/attack_mixA0p4.json"
```

### 7.3 改进 B：按说话人固定所用系统（`_mix0p4spk`）

```bash
python -m a082.admix --vpc-root "$R" --level spk --p 0.4
python -m a082.eval.vpc run --vpc-root "$R" --suffix _mix0p4spk
python -m a082.bonus.sysclf split --vpc-root "$R" --mix-suffix _mix0p4spk --p 0.4 --level spk
for subset in pred_knn pred_tts true_knn true_tts; do
  python -m a082.bonus.attack train --vpc-root "$R" --mix-suffix _mix0p4spk --subset "$subset"
done
python -m a082.bonus.attack analyse --vpc-root "$R" --mix-suffix _mix0p4spk \
  --labels work/bonus/labels/mix0p4spk \
  --models single=exp/asv_anon_mix0p4spk \
           knn=exp/asv_anon_mix0p4spk__pred_knn \
           tts=exp/asv_anon_mix0p4spk__pred_tts \
           true_knn=exp/asv_anon_mix0p4spk__true_knn \
           true_tts=exp/asv_anon_mix0p4spk__true_tts \
  --json "$W/bonus/attack_mix0p4spk.json"
```

### 7.4 有损转码后的隐私与可用性（`opus12k`）

```bash
for suffix in _orig _knn1 _tts _mix0p4; do
  python -m a082.bonus.transcode make --vpc-root "$R" --suffix "$suffix" --codec opus12k
  python -m a082.bonus.transcode evaluate --vpc-root "$R" --suffix "$suffix" --codec opus12k
done
```

## 8. 汇总

```bash
python -m a082.eval.vpc report --vpc-root $R --out results/table1.md --json results/table1.json --fig4 results/fig4.png
```

`results/table1.md` 逐行列出我们的结果、论文的数字和判定；`results/fig4.png` 是混合比例与 EER、UAR 的关系图。再运行 `make_web_results.py` 生成网页结果页的数据（不传 `--attack` 和 `--sysclf` 时只写 `results.json`、保留原有 `bonus.json`，传入不存在的路径会直接报错）：

> **注意：** `bonus.json` 的增量更新以实验类别为单位（攻击实验组：`mix_single`、`mix_separated`、`mix_knn_only`、`mix_layers`；分类器组：`sysclf_accuracy`）。仅传 `--sysclf` 时保留已有攻击实验组；仅传 `--attack` 时保留已有分类器组，并先清除攻击实验组的历史派生字段（如新输入缺少三层分解所需字段时不会沿用失效的旧 `mix_layers`）。两项皆不传时不读取或改写原有的 `bonus.json`。

主表至少要有一行可识别的实验，允许只复现部分系统。EER、UAR 使用 0–100 的百分数，WER 非负且允许超过 100%，分类准确率使用 0–1 的比例。输入路径不存在、指标非法或更新加分结果时发现历史加分文件损坏，脚本会在发布前报错。

输出先写到临时目录，再逐文件原子替换。两个文件不具备整体原子性。第二次替换失败时脚本会尝试恢复原主表，若恢复也失败，请按报错路径取回备份。建议继续优先输出到独立目录，核对结果后再更新网页数据。

```bash
# 仅生成主实验结果（保留已有 bonus.json）
python scripts/make_web_results.py --table results/table1.json --out "$W/web_results"

# 同时生成主实验与加分实验结果（含定性判据和 p=0.4 三层分解）
python scripts/make_web_results.py --table results/table1.json \
  --attack "$W/bonus/attack_mix0p4.json" --sysclf "$W/bonus/sysclf_eval.json" --out "$W/web_results"
```

确认无误后再复制到 `webapp/`（服务默认读取 `webapp/results.json` 与 `webapp/bonus.json`）。网页演示的目标说话人池用 LibriSpeech test-clean 的 6 个说话人（1089、1188、121、1995、2961、4507）建（网盘里已有建好的 `pool_demo/`）：

```bash
python -m a082.knnvc.pool scan-tree $W/corpora/LibriSpeech/test-clean $W/pool_demo_all.json --ext .flac
python -c "import json; m=json.load(open('$W/pool_demo_all.json')); json.dump({k: m[k] for k in ('1089','1188','121','1995','2961','4507')}, open('$W/pool_demo.json','w'))"
python -m a082.knnvc.pool build $W/pool_demo.json $W/cache/pool_demo
```

## 数据许可

VoxCeleb 与 IEMOCAP 的原始音频和匿名化后的音频都不随本项目分发；网盘只有模型权重、网页演示用的目标池（LibriSpeech test-clean 的 6 个说话人，CC BY 4.0）和 LibriSpeech test-clean 的几句样例。
