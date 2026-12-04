
## 音素匹配与术语打分

第一阶段把最终转写转换为带原文位置的音素序列。匹配器先粗筛可能命中的词表候选，再在候选位置附近做局部精确对齐。「当前卡赚吗」里的「卡赚」可以单独和「卡钻」比较，句中其他文字照常保留。不同长度的候选也可能覆盖同一位置，由后续规则决定采用哪个改写。

局部对齐使用加权编辑距离。相同音素代价为 0，配置的近似音素或声调差异代价为 0.5，普通替换、插入或删除代价为 1。相似度为 1 减去最低对齐代价除以候选术语的音素数。假设术语有六个音素，代价 0.5 对应约 0.917，代价 1 对应约 0.833。这两个数字用于演示公式。「卡赚 → 卡钻」另有转写回归用例。

候选还要通过长度阈值、词界及产品规则。术语可配置加分和排除短语，第二阶段按完整无声调拼音和候选分差补漏。井名还检查完整编号及登记写法，仍有歧义时将候选交给后端判断是否需要追问。

本仓库收录部署锁定的 asr-corrector 0.10.0 源码和 Pipecat 接入摘录。完整部署另需原项目资源与配置。

- [音素转换](../asr-corrector/src/asr_corrector/vendor/asr_hotword/algo_phoneme.py)
- [候选检索](../asr-corrector/src/asr_corrector/vendor/asr_hotword/rag_fast.py)
- [编辑代价与对齐](../asr-corrector/src/asr_corrector/vendor/asr_hotword/algo_calc.py)
- [术语与井名接入](../pipecat/deployments/snowwolf/speech/speech_correction.py)
- [纠错回归用例](../pipecat/tests/test_speech_correction.py)
