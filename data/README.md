# 数据目录说明

本目录只包含数据、来源证据和核验记录。原有 `origanal` 拼写保持不变，没有改动原始文件，也没有添加分析或模型代码。

## 先读哪些文件

| 目的 | 文件或目录 |
| --- | --- |
| 行业就业历史分析 | `origanal/`：PAYEMS 和 11 个行业，共 12 条月度就业序列 |
| 原始历史版本 | `vintages/`：PAYEMS、UNRATE、ICSA、CPIAUCNS 的 ALFRED 文件；CES 原解压文件 |
| 非农首次公布目标值 | `release_records/bls/bls_first_release_verified.csv` |
| 2020 年 4 月更正记录 | `release_records/bls/bls_payroll_corrections.csv` |
| 政策决策标签与目标区间 | `release_records/fomc/fomc_decision_verified.csv` |
| 官方周报日期与数值核对 | `release_records/dol/dol_weekly_release_verified.csv` |
| ICSA 两处来源差异 | `release_records/dol/icsa_source_exceptions.csv` |
| 各系列发布、修订和历史版本对应关系 | `manifests/release_calendar.csv` |
| 统一截止点的原始水平值快照 | `verified/asof_2026-11-06_0900_et.csv` |
| 截止点最新可用观察值与 claims 参考周 | `manifests/cutoff_information_set.csv` |
| 历史起点的数据可用性检查 | `manifests/origin_information_coverage.csv` |
| 单位、频率和季调方式 | `manifests/series_metadata_verified.csv` |
| 文件来源、大小和 SHA-256 | `manifests/source_inventory.csv` |
| 未解决问题、预期缺失和获取失败 | `manifests/missing_data_report.csv` |
| 本次新增的官方证据 | `release_records/verification_2026-11-23/` |

## 数据口径

- PAYEMS 和 11 个行业：月度、季调、千人。UNRATE：月度、季调、百分比。
- ICSA：截至周六的周度、季调、人数。CPIAUCNS：月度、未季调、1982–1984=100 指数。
- DFEDTARL、DFEDTARU：日度目标区间，单位为百分比。声明日期与利率生效日期分开保留。
- 不同频率的数据应按日期和实际公布时间关联，不能按行号合并。
- `value` 保留原数值口径。没有计算 CPI 同比、ICSA 月度差、就业回归特征或模型结果。

## 重要异常

1. 2020-04 非农最初公布为 **-20,500 千人**，2020-05-11 官方更正为 **-20,537 千人**。首次公布目标使用前者；后者另存。更正的具体日内时间尚未核实，不补写 08:30。
2. 2025-10 与 2025-11 就业估计在 2025-12-16 同时首次发布。保留两个目标值，但按最终 Proposal 剔除 2025-10 anchor。22 个目标值不代表每个预测期都有 22 个有效预测。
3. 2025-10 UNRATE、CPI 未公布，原始空值保留。
4. ICSA 的 2017-03-18 周存在 ALFRED 早期值与官方归档报告差异；2018-03-17 周的 ALFRED 导出缺少 2018-03-22 首次公布点。两边记录都保留，详见例外表和来源正文。2018-03-29 的修订值 227,000 可由当日 DOL 报告核对。
5. DOL 的 `/press/2019/010318.pdf` 文件名年份异常，正文实际发布日为 2019-01-03。保留原 URL，不擅自改名或改写来源。

## 时间字段与状态

- `observation_date` / `target_month`：经济数据对应的观察期。
- `release_datetime_et`：已取得证据的发布时间，采用带夏令时偏移的 America/New_York ISO 格式。
- `vintage_start_date` / `vintage_end_date`：ALFRED 的日级版本区间。原文件空的结束日期表示开放端点。
- `retrieved_at_utc`：本次取得证据的时间；原文件修改时间不冒充下载时间。
- `VERIFIED`：该记录所列核验维度已有证据。`PARTIAL`：仍有字段或来源关系待核实。`MISSING`：预期未公布或资料未取得，原因见 notes。`BLOCKED`：被访问限制阻止。

`release_calendar.csv` 的状态涵盖时间与版本记录，不应把“发布日已核实”理解为所有历史修订值均逐个独立复核。

对于统一截止点和历史起点检查，优先使用官方报告页头。若版本日期早于截止日，可以确定该日级版本早于之后某日 09:00，但其具体发布时间仍保持空白，`eligibility_basis` 明确写出日期边界依据。**同一截止日的版本必须有实际日内证据，不能套用这个规则。**

`asof_2026-11-06_0900_et.csv` 是原始水平值的长表快照，并非训练表。历史回测应使用各自起点的版本，不能把这一份快照用于全部历史起点。

新证据中的 DOL JSON 多为官方 PDF 第一页的文字快照，记录原响应 SHA-256、URL 和获取时间；它们不是完整原始 PDF。关键异常和会议纪要另保留了完整 PDF。BLS JSON 保留报告页头与正文节选；联合发布异常另保留完整文本。

## Local-only CES vintage archive

The 226 extracted CSV files in `data/vintages/cesvinall_bls/` are kept locally and excluded from Git because of their combined size. Download the official archive from [BLS](https://www.bls.gov/web/empsit/cesvinall.zip), as documented in the [CES vintage data guide](https://www.bls.gov/web/empsit/cesvininfo.htm), and extract its CSV files into that directory. Match each file's `relative_path` in `data/manifests/source_inventory.csv` and compare its SHA-256 with the `sha256` field. These hashes identify the recorded local copies; an updated official archive may have different hashes.
