# 叶顶间隙滑移 / 温度跳跃修正

低压 ³He 下叶顶间隙内的 Knudsen 数不可忽略。开启本修正后，每个算例会把机匣上正对叶顶的那一圈面
（`Shroud_TipBand`）从主流道机匣中精确拆出，并在叶顶与这圈机匣带上施加 Beskok–Karniadakis 速度滑移、
热蠕变与温度跳跃边界；主流道机匣保持原来的反转无滑移粗糙壁。关闭时整条链路与原来完全一致。

## 何时生效

| 环节 | 关闭（默认） | 开启 |
|---|---|---|
| TurboGrid 网格 | 模板 `.tst` 原样使用 | 「手动层数」时，先把 `Number Of Shroud Tip Elements` 改写到算例目录里的模板副本 `turbogrid_template_tip<N>L.tst`，再交给 `Run-GeometryMeshing.ps1` |
| 生成 `.def` | `BaseModel.cfx` + CFX-Pre `gtmImport` | 拆分 `Shroud_TipBand` → 改写滑移 CCL → `cfx5gtmconv` 直接合成 `.def` → `cfx5cmds -read` 回读校验 |
| 求解 / 续算 / 后处理 | 不变 | 不变（仍用 `update_bc.ccl` 覆盖 `MyBackPressure`） |
| 帕累托导出 | 只生成网格 | 另在每个算例目录生成可直接运行的 `Impeller_TipSlip.def` |

DOE、主动学习、帕累托导出三条入口都走同一套代码（`tip_clearance` 包）。独立脚本 `DOE.py` 不在 GUI 链路上，未接入。

## 1. 拆分 `Shroud_TipBand`

```
cfx5gtmconv -o Impeller_Mesh.gtm view.def
cfx5export -cgns -HDF5 -geometry -boundaries-as-faces view.def
  → 读 CGNS（h5py + numpy），只缝合 INFLOW Passage↔OUTFLOW INBlock、OUTFLOW Passage↔INFLOW OUTBlock
  → 从 BLD SHROUD TIP 每个四边形出发，沿六面体对面按整数节点 ID 逐层步进，直到落在 SHROUD Passage 上
  → 写 CFX-5 ASCII（5.6D，节点重排 [0,1,3,2,4,5,7,6]，CGNS F1..F6 → CFX5 面号 5,3,2,4,1,6）
cfx5gtmconv -o -ig "-n -D" -icem split.cfx5 Impeller_Mesh_ShroudTipBand.gtm
```

- **层数不写死**：步进一直走到离开网格为止，实际层数与每列柱高都会记录下来；同一网格各列层数必须一致。
- **GGI 不合并**：`SHROUD TIP GGI SIDE 1/2` 的重合节点保持独立（`-ig "-n -D"`，同时保留断连 2D 区域的命名子面与复合区域），其余命名 2D 区域全部保留（`-icem`）。
- **校验**：输出网格会再导出一次核对节点数、单元数和每个区域的面数，并要求 `Shroud_TipBand` 与 `BLD_SHROUD_TIP` 面数 1:1。
- 拆分脚本 `tip_clearance/split_tipband.py` 只依赖标准库、numpy、h5py，默认由 ANSYS 自带的 Python
  （`<ANSYS>/commonfiles/CPython/3_10/winx64/Release/python/python.exe`）执行；GUI 所用的 Python 不需要装 h5py。

拆分后的区域名都带下划线，例如 `R1`（唯一的体区域）、`BLD_SHROUD_TIP`、`SHROUD_Passage`、`Shroud_TipBand`、
`HUB_Passage`、`PER1_INBlock`、`SHROUD_TIP_GGI_SIDE_1_Passage`、`BLD_HIGH_GEO_HIGH` 等。

## 2. 滑移 CCL

模板 CCL 中的区域名会自动映射到拆分后的名字（`INBlock HUB` → `HUB_INBlock`、`BLD HIGH` →
`BLD_HIGH_GEO_HIGH,BLD_HIGH_GEO_LOW`、`SHROUD TIP GGI SIDE 1` → `SHROUD_TIP_GGI_SIDE_1_Passage` 等），然后强制设为：

| 边界 | 区域 | 动量 | 传热 | 粗糙度 |
|---|---|---|---|---|
| `bladetip` | `BLD_SHROUD_TIP` | Specified Shear：`TipShearX/Y/Z` | HTC = `hJump`，外部温度 `TwallJump` | Smooth Wall |
| `shroudtip` | `Shroud_TipBand` | Specified Shear：`ShroudShearX/Y/Z` | HTC = `hJump`，外部温度 `TwallJumpShroud` | Smooth Wall |
| `R1 Shroud` | `SHROUD_INBlock,SHROUD_OUTBlock,SHROUD_Passage` | No Slip Wall，Counter Rotating Wall | 沿用模板 | 沿用模板（Rough Wall） |

每个算例还会写入：`hTip`、`sigmaV`、`sigmaT`、`MyBackPressure`（当前背压）、`MySpeed`（运行设置中的转速），
并把 `omega`、域转速绑定到 `MySpeed`，出口静压绑定到 `MyBackPressure`。任何拆分区域若没有被某个边界覆盖，
会直接报错，避免 CFX 静默生成默认壁面。

内置模板 `tip_clearance/ccl_templates/shroud_tipband_slip.ccl` 取自在 CFX 25.1 上验证过的
`ParetoCase_02_F05/sliptip_las_temre_ShroudTipBand.def`。也可以选自己的 `.ccl` 或 `.def`（`.def` 会先用
`cfx5cmds -read` 读出 CCL）。仓库根目录的 `sliptip_las_temre_readback.ccl` 是一份历史回读文件，其中域和多数边界
仍用未拆分网格的名字，却把 `shroudtip` 绑在只有拆分网格才有的 `Shroud_TipBand` 上，且 `hTip = 1 [mm]`、
`omega = 10500 [rev min^-1]`、出口 `11 [Pa]` 都是写死的，不能直接拿来跑；用它当模板时上述问题会被自动纠正。

### `hTip` 取值

| 选项 | 取值 |
|---|---|
| 设计变量 TipClear（默认） | 当前样本的 `TipClear`；没有样本时读算例 `run_turbogrid.tst` 的 `SHROUD TIP/Tip Clearance`，再不行才用网格实测值 |
| 网格实测柱高均值 | 拆分时各列叶顶面心到机匣面心距离的平均值 |
| 手动指定 | 固定值（mm） |

TurboGrid 以法向距离（`Option = Normal Distance`）构造间隙，所以 `TipClear` 才是真实间隙；网格面心距离在曲面上
略偏小（例如 0.7 mm 的算例实测均值 0.6895 mm），因此只作交叉校验：两者相差超过 25% 会在报告里给出警告。

### 壁温 Profile

`R1 Shroud` 壁温函数默认沿用模板里的 CSV（内置模板为 `D:/Kn/shroud_Twall_profile.csv`）；也可以在界面里指定
别的 CSV。生成 `.def` 前会检查文件存在、`[Data]` 中有 Temperature 列，以及模板引用的物性表（RGP）存在。

## 3. TurboGrid 叶顶间隙层数

层数在 `.tst` 顶层 `MESH DATA:` 块的 `Number Of Shroud Tip Elements`。TurboGrid 25.1 规则文件 `TGRules.ccl` 中
`Shroud Tip Distribution Option` 只允许 `End Ratio`、`Element Count and Size`、`Uniform`，三者都使用该层数。

- **沿用模板值**：界面显示模板里的层数与分布方式，不改动模板。
- **手动设置**：2–64 层；必须大于 `Number Of Constant Shroud Tip Elements`。只改这一行，占位符与 CRLF 原样保留。
  建 `.def` 时还会核对网格实测层数等于设定值，不等则该算例不求解。

## 4. 界面设置（环境页）

勾选「套用叶顶间隙修正」后展开：滑移 CCL 模板、层数方式与手动层数、`hTip` 来源与手动值、动量调节系数 σv、
热调节系数 σT（默认均为 0.8）、Shroud 壁温 Profile、拆分用 Python。路径留空即用默认值。「校验环境」会同时检查
模板、Profile、`cfx5gtmconv`/`cfx5export`/`cfx5cmds`、拆分用 Python 以及模板层数设置。

设置保存在配置文件的 `tip_slip` 段：

```json
"tip_slip": {
  "enabled": true, "ccl_template": "", "tip_layers_mode": "manual", "tip_layers": 12,
  "htip_source": "design", "htip_mm": 0.7, "sigma_v": 0.8, "sigma_t": 0.8,
  "shroud_twall_profile_csv": "", "split_python": "", "verify_split": true
}
```

## 5. 算例目录里多出的文件

| 文件 | 内容 |
|---|---|
| `tip_slip_report.json` | 拆分统计、实测层数与柱高、`hTip` 及来源、背压/转速/调节系数、Profile、区域映射、回读校验结果、警告 |
| `tip_slip_split.json` | 拆分脚本的原始统计（含各区域面数） |
| `tip_slip_case.ccl` / `tip_slip_readback.ccl` | 写入 `.def` 的 CCL 与从 `.def` 回读的 CCL |
| `turbogrid_template_tip<N>L.tst` | 手动层数时的模板副本 |

结果元数据 `CFX_Results.meta.json` 会记录 `boundary_model = "tip_slip"`。开关状态与已有结果不一致时，
旧结果不会被复用；目录里已有用另一种壁面模型求出的 OUT/RES 时，该算例直接报错（归为基础设施问题，
不计入失败样本），请换新目录重算。

## 6. 真机验证（win-ansys，ANSYS 2025 R1）

见 PR 描述中的验证记录。
