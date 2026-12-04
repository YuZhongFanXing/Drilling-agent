"""Unified term and well-name correction tested without importing the speech pipeline."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "deployments/snowwolf"))
from speech.speech_correction import SpeechCorrector  # noqa: E402


@pytest.fixture(scope="module")
def deployment_corrector():
    pytest.importorskip("asr_corrector")
    from speech.speech_correction import create_correction

    data = Path(__file__).parents[1] / "deployments/snowwolf/data/runtime"
    return create_correction(
        {
            "STT_CORRECTION_LEXICON": str(data / "terms.txt"),
            "STT_CORRECTION_WELL_LEXICON": str(data / "well_names.txt"),
            "STT_CORRECTION_TERM_BONUSES": str(data / "asr_term_bonuses.json"),
        }
    )


@pytest.fixture
def corrector_for_names(tmp_path):
    pytest.importorskip("asr_corrector")
    terms = Path(__file__).parents[1] / "deployments/snowwolf/data/runtime/terms.txt"

    def load(names):
        wells = tmp_path / "well_names.txt"
        wells.write_text("\n".join(names) + "\n", encoding="utf-8")
        return SpeechCorrector(terms, wells)

    return load


@pytest.mark.skipif(sys.version_info[:2] != (3, 12), reason="asr-corrector requires Python 3.12")
def test_real_terms_and_boundaries(tmp_path):
    pytest.importorskip("asr_corrector")
    lexicon = tmp_path / "terms.txt"
    lexicon.write_text("司钻\n井控\n压井\n", encoding="utf-8")
    engine = SpeechCorrector(lexicon)
    assert engine.correct("丝钻检查井控。") == "司钻检查井控。"
    assert engine.correct("司钻检查井控。") == "司钻检查井控。"
    assert engine.correct("丝，钻 A12 3.14") == "司钻 A12 3.14"
    assert engine.correct("A12 3.14") == "A12 3.14"
    lexicon.write_text("\n", encoding="utf-8")
    with pytest.raises(ValueError, match="multi-character"):
        SpeechCorrector(lexicon)


@pytest.mark.skipif(sys.version_info[:2] != (3, 12), reason="asr-corrector requires Python 3.12")
def test_near_phonemes_and_shared_lexicon(tmp_path):
    pytest.importorskip("asr_corrector")
    lexicon = tmp_path / "terms.txt"
    lexicon.write_text("# 业务术语\n\n键槽卡钻\n", encoding="utf-8")
    engine = SpeechCorrector(lexicon)
    assert engine.correct("剑草卡赞") == "键槽卡钻"
    assert engine.correct("键槽卡钻") == "键槽卡钻"
    assert engine.correct("") == ""


@pytest.mark.skipif(sys.version_info[:2] != (3, 12), reason="asr-corrector requires Python 3.12")
def test_correction_respects_dictionary_word_boundaries(tmp_path):
    pytest.importorskip("asr_corrector")
    lexicon = tmp_path / "terms.txt"
    lexicon.write_text("井史\n", encoding="utf-8")

    result = SpeechCorrector(lexicon).correct_result("油井试采，井试")

    assert result.text == "油井试采，井史"
    assert [(change.source, change.start, change.end) for change in result.changes] == [
        ("井试", 5, 7)
    ]


@pytest.mark.skipif(sys.version_info[:2] != (3, 12), reason="asr-corrector requires Python 3.12")
def test_well_lexicon_is_entity_source(tmp_path):
    pytest.importorskip("asr_corrector")
    lexicon = tmp_path / "terms.txt"
    lexicon.write_text("司钻\n", encoding="utf-8")
    wells = tmp_path / "well_names.txt"
    wells.write_text("华探8\n", encoding="utf-8")
    engine = SpeechCorrector(lexicon, wells)
    result = engine.correct_result("华潭8的井况")
    assert result.text == "华探8的井况"
    assert [(match.source, match.entity) for match in result.entities] == [("华潭8", "华探8")]
    assert engine.well_records(result) == [
        {
            "source": "华潭8",
            "well_name": "华探8",
            "score": result.entities[0].score,
            "start": 0,
            "end": 3,
            "exact": False,
        }
    ]


@pytest.mark.skipif(sys.version_info[:2] != (3, 12), reason="asr-corrector requires Python 3.12")
def test_well_lexicon_matches_homophones_of_common_phrases(tmp_path):
    pytest.importorskip("asr_corrector")
    lexicon = tmp_path / "terms.txt"
    lexicon.write_text("司钻\n", encoding="utf-8")
    wells = tmp_path / "well_names.txt"
    wells.write_text("津添\n", encoding="utf-8")
    engine = SpeechCorrector(lexicon, wells)

    result = engine.correct_result("检查今天")

    assert result.text == "检查津添"
    (record,) = engine.well_records(result)
    assert (record["source"], record["start"], record["end"]) == ("今天", 2, 4)
    assert (record["well_name"], record["exact"]) == ("津添", False)


@pytest.mark.skipif(sys.version_info[:2] != (3, 12), reason="asr-corrector requires Python 3.12")
def test_strict_stage_preserves_ambiguous_homophones():
    corrector = pytest.importorskip("asr_corrector")
    engine = corrector.IndexedCorrector(["司钻", "私钻"], threshold=1.0, margin=0.08, min_chars=2)
    assert engine.correct("丝钻")[0] == "丝钻"


def test_unsupported_python_fails_before_loading_resources(monkeypatch, tmp_path):
    from speech import speech_correction

    monkeypatch.setattr(speech_correction.sys, "version_info", (3, 14))
    with pytest.raises(RuntimeError, match="Python 3.12"):
        SpeechCorrector(tmp_path / "absent.txt")


@pytest.mark.skipif(sys.version_info[:2] != (3, 12), reason="asr-corrector requires Python 3.12")
def test_deployment_terms_and_wells_are_separate_outputs(deployment_corrector):
    engine = deployment_corrector
    result = engine.correct_result("剑草卡钻是什么？华潭8的井况")
    assert result.text == "键槽卡钻是什么？华探8的井况"
    assert [(change.source, change.target, change.kind) for change in result.changes] == [
        ("剑草卡钻", "键槽卡钻", "term"),
        ("华潭8", "华探8", "entity"),
    ]
    assert result.indexed == ()
    assert [match.entity for match in result.entities] == ["华探8"]
    assert engine.well_records(result)[0]["well_name"] == "华探8"
    spoken = engine.correct_result("湖中衣井底当前井深是多少？")
    assert spoken.text.startswith("呼中1井")
    assert engine.well_records(spoken)[0]["well_name"] == "呼中1"
    original = "湖中衣警的当前景深是多少？"
    expected = "呼中1井的当前井深是多少？"
    assert engine.correct(original) == expected
    assert engine.correct(expected) == expected
    assert engine.correct("呼中1井底压力") == "呼中1井底压力"
    result = engine.correct_result("天湾102景的地层分布是什么？")
    assert result.text == "天湾102井的地层分布是什么？"
    assert [(change.source, change.target) for change in result.changes] == [("景", "井")]
    assert [(match.entity, match.end) for match in result.entities] == [("天湾102", 5)]
    assert engine.correct("天湾102景当前井深") == "天湾102井当前井深"
    assert engine.correct("天湾102警报") == "天湾102警报"
    assert engine.correct("天湾102静下来") == "天湾102静下来"
    assert engine.correct("检查警报") == "检查警报"
    for raw, expected in [
        ("键槽卡钻是什么？", "键槽卡钻是什么？"),
        ("狗腿肚", "狗腿度"),
        ("遏制井喷", "遏制井喷"),
        ("定向井是什么？", "定向井是什么？"),
    ]:
        assert engine.correct(raw) == expected

    question = "查询1123的设计剖面。"
    assert engine.correct_with_candidates(question) == (question, ())
    (match,) = engine.correct_result(question).entities
    assert match.entity == "1123"
    (match,) = engine.correct_result("查询112_3的设计剖面。").entities
    assert match.entity == "112_3"

    question = "主炭一的设计施工进度数据是什么？"
    text, choices = engine.correct_with_candidates(question)
    assert text == question
    assert choices


def test_spoken_well_number_requires_a_unique_reading_for_homophones(tmp_path):
    pytest.importorskip("asr_corrector")
    terms = tmp_path / "terms.txt"
    terms.write_text("井深\n")
    wells = tmp_path / "well_names.txt"
    wells.write_text("呼中1\n呼中2\n")
    engine = SpeechCorrector(terms, wells)
    assert engine.correct("湖中衣井底当前井深是多少？").startswith("呼中1井")
    assert engine.correct("湖中衣服") == "湖中衣服"
    assert engine.correct("呼中2井的井深") == "呼中2井的井深"
    wells.write_text("呼中1\n湖中1\n")
    engine = SpeechCorrector(terms, wells)
    assert engine.correct("湖中衣井") == "湖中衣井"
    assert engine.correct("呼中医的记录") == "呼中医的记录"
    assert engine.correct("乎中一的记录") == "乎中一的记录"


@pytest.mark.skipif(sys.version_info[:2] != (3, 12), reason="asr-corrector requires Python 3.12")
def test_literal_spoken_well_numbers_respect_word_and_number_boundaries(tmp_path):
    pytest.importorskip("asr_corrector")
    terms = tmp_path / "terms.txt"
    terms.write_text("井深\n", encoding="utf-8")
    wells = tmp_path / "well_names.txt"
    wells.write_text(
        "呼中1\n新湖1\n新湖101\n天湾102\n曙探1\n英雄2\n路一1\n",
        encoding="utf-8",
    )
    engine = SpeechCorrector(terms, wells)

    for source, expected in (
        ("查一下呼中一", "查一下呼中1"),
        ("呼中一的设计剖面数据是什么？", "呼中1的设计剖面数据是什么？"),
        ("对比天湾一零二和曙探一", "对比天湾102和曙探1"),
        ("新湖一零一有记录吗？", "新湖101有记录吗？"),
        ("查一下路一一", "查一下路一1"),
        ("呼中一共打了多久", "呼中一共打了多久"),
        ("呼中一百", "呼中一百"),
        ("呼中一A井", "呼中一A井"),
        ("英雄二战", "英雄二战"),
        ("湖中衣的材质", "湖中衣的材质"),
        ("呼中心的记录", "呼中心的记录"),
    ):
        assert engine.correct(source) == expected

    result = engine.correct_result("查一下呼中一")
    assert [(match.source, match.entity, match.start, match.end) for match in result.entities] == [
        ("呼中一", "呼中1", 3, 6)
    ]


@pytest.mark.skipif(sys.version_info[:2] != (3, 12), reason="asr-corrector requires Python 3.12")
def test_spoken_number_homophones_keep_their_number_and_word_boundaries(tmp_path):
    pytest.importorskip("asr_corrector")
    terms = tmp_path / "terms.txt"
    terms.write_text("井深\n", encoding="utf-8")
    wells = tmp_path / "well_names.txt"
    wells.write_text(
        "呼中1\n曙探1\n英雄2\n新湖1\n新湖101\n",
        encoding="utf-8",
    )
    engine = SpeechCorrector(terms, wells)

    for source, expected in (
        ("呼中1设计剖面数据多少？", "呼中1设计剖面数据多少？"),
        ("呼中一设计剖面数据多少？", "呼中1设计剖面数据多少？"),
        ("呼中医设计剖面数据多少？", "呼中1设计剖面数据多少？"),
        ("乎中一设计剖面数据多少？", "呼中1设计剖面数据多少？"),
        ("呼中医的设计剖面数据是什么？", "呼中1的设计剖面数据是什么？"),
        ("乎中一的设计剖面数据是什么？", "呼中1的设计剖面数据是什么？"),
        ("查一下呼中医。", "查一下呼中1。"),
        ("呼中医呢？", "呼中1呢？"),
        ("呼中医和曙探衣，分别多深？", "呼中1和曙探1，分别多深？"),
        ("曙探衣", "曙探1"),
        ("暑探一", "曙探1"),
        ("新湖一零衣的记录", "新湖101的记录"),
        ("呼中医学院", "呼中医学院"),
        ("呼中医生", "呼中医生"),
        ("呼中医疗", "呼中医疗"),
        ("英雄而的故事", "英雄而的故事"),
        ("乎中医的记录", "乎中医的记录"),
        ("湖中衣的材质", "湖中衣的材质"),
        ("呼中心", "呼中心"),
        ("呼中一共打了多久", "呼中一共打了多久"),
    ):
        assert engine.correct(source) == expected

    wells.write_text("呼中1\n景下2\n", encoding="utf-8")
    result = SpeechCorrector(terms, wells).correct_result("呼中1景下二")
    assert result.text == "呼中1景下2"
    assert [match.entity for match in result.entities] == ["呼中1", "景下2"]


@pytest.mark.skipif(sys.version_info[:2] != (3, 12), reason="asr-corrector requires Python 3.12")
def test_formation_design_and_data_stay_distinct(deployment_corrector):

    engine = deployment_corrector

    for source, expected in (
        ("设Q2-35井的设计井深是多少米？", "涩Q2-35井的设计井深是多少米？"),
        ("天湾102的地层设计是什么样？", "天湾102的地层设计是什么样？"),
        ("天湾一零二的地层设计是什么样？", "天湾102的地层设计是什么样？"),
        ("天湾102的地层数据是什么样？", "天湾102的地层数据是什么样？"),
        ("天湾102的地层设技是什么样？", "天湾102的地层设技是什么样？"),
        ("天湾102的地层数剧是什么样？", "天湾102的地层数剧是什么样？"),
        ("中石大阶梯提素模型怎么用？", "中石大阶梯提速模型怎么用？"),
        ("气动轿车", "气动绞车"),
        ("柴油济公", "柴油机工"),
        ("出门坐轿车还是地铁？", "出门坐轿车还是地铁？"),
        ("济公是谁？", "济公是谁？"),
        ("技工岗位招人吗？", "技工岗位招人吗？"),
        ("这个菠萝怎么切？", "这个菠萝怎么切？"),
        ("他的祖坟在村边。", "他的祖坟在村边。"),
        ("水泼到地板了。", "水泼到地板了。"),
        ("这个戒指是银环。", "这个戒指是银环。"),
    ):
        assert engine.correct(source) == expected


@pytest.mark.skipif(sys.version_info[:2] != (3, 12), reason="asr-corrector requires Python 3.12")
def test_product_priority_terms_and_word_boundaries(deployment_corrector):
    """Replay reported spelling and synthetic near misses with packaged resources."""

    engine = deployment_corrector
    for source, expected in (
        ("转压", "钻压"),
        ("在井作业中转压是什么意思？", "在井作业中钻压是什么意思？"),
        ("今天的转压正常吗？", "今天的钻压正常吗？"),
        ("当前转压是多少？", "当前钻压是多少？"),
        ("推荐转压和转速是多少？", "推荐钻压和转速是多少？"),
        ("当前的卡赚风险是多少？", "当前的卡钻风险是多少？"),
        ("井下发生卡赚怎么办？", "井下发生卡钻怎么办？"),
        ("转杆", "转杆"),
        ("转压，转压。", "钻压，钻压。"),
    ):
        result = engine.correct_result(source)
        assert result.text == expected
        assert engine.correct(expected) == expected
        assert all(change.kind == "term" for change in result.changes)

    for sentence in (
        "转速是多少？",
        "他转头看了一眼。",
        "请检查设备运转压力。",
        "旋转压力传感器。",
        "把转速和钻速分别列出来。",
        "为了控制井底压力需要增压。",
        "检查增压泵。",
        "用信用卡赚钱。",
        "中转压缩机",
        "作业中转压缩机是否正常？",
        "当前钻压和转速是多少？",
    ):
        assert engine.correct(sentence) == sentence


@pytest.mark.parametrize(
    "source",
    ["转压法", "转压成型"],
)
def test_ambiguous_manufacturing_input_with_product_priority(source, deployment_corrector):

    engine = deployment_corrector
    result = engine.correct_result(source)
    assert result.text == source
    assert not result.changes
    assert engine.correct(source.replace("转", "钻")) == source.replace("转", "钻")

    result = engine.correct_result(f"当前转压是多少，{source}呢？")
    assert result.text == f"当前钻压是多少，{source}呢？"
    assert [(change.source, change.target) for change in result.changes] == [("转压", "钻压")]


def test_unweighted_lexicon_preserves_ambiguous_technical_terms(tmp_path):
    pytest.importorskip("asr_corrector")
    lexicon = tmp_path / "terms.txt"
    lexicon.write_text("钻压\n", encoding="utf-8")
    engine = SpeechCorrector(lexicon)
    for source in ("转压法", "转压成型", "转压", "在井作业中转压是什么意思？"):
        assert engine.correct(source) == source


def test_well_prefix_correction_and_confirmation_use_registered_numbers(corrector_for_names):
    engine = corrector_for_names(
        (
            "曙探1",
            "呼中1",
            "庙探1",
            "苗探1",
            "天湾102",
            "NB1090-1",
            "112_1",
            "bDT21007",
            "SH2513",
            "苏东48-7C4",
            "KK-368",
            "EBST-6-6H",
            "440",
            "8007",
            "80071",
            "SUDR-184AX",
            "鲁探1",
            "路探1",
            "麓探1",
            "萨303-2101H",
        )
    )

    for source, expected in (
        ("曙探一的设计施工进度", "曙探1的设计施工进度"),
        ("湖中一的记录", "呼中1的记录"),
        ("庙探一的井深", "庙探1的井深"),
        ("苗探一的井深", "苗探1的井深"),
        ("呼中１的井深", "呼中1的井深"),
        ("呼中幺的井深", "呼中1的井深"),
        ("天湾一〇两井的井深", "天湾102井的井深"),
        ("NB一零九零-一的井深", "NB1090-1的井深"),
        ("NB1090杠1的井深", "NB1090-1的井深"),
        ("N B 幺零九零杠幺井的井深", "NB1090-1井的井深"),
        ("请用 EISC NB1090杠1井查井深", "请用 EISC NB1090-1井查井深"),
        ("一一二下划线一井的井深", "112_1井的井深"),
        ("B D T 二幺零零七", "bDT21007"),
        ("S H 二五幺三", "SH2513"),
        ("苏东四八杠七 C 四", "苏东48-7C4"),
        ("kk杠368", "KK-368"),
        ("查一下kk杠368井的井深", "查一下KK-368井的井深"),
        ("ebst杠6杠6h井的井深", "EBST-6-6H井的井深"),
    ):
        assert engine.correct_with_candidates(source) == (expected, ())

    spoken_name = "N B 幺零九零杠幺"
    question = f"查一下{spoken_name}井的井深。"
    result = engine.correct_result(question)
    (match,) = result.entities
    assert result.text == "查一下NB1090-1井的井深。"
    assert match.entity == "NB1090-1"
    assert match.source == question[match.start : match.end] == spoken_name

    for source, expected, well in (
        ("KK-368井", "KK-368井", "KK-368"),
        ("440井", "440井", "440"),
        ("四四零井", "440井", "440"),
        ("八零零七井", "8007井", "8007"),
        ("八零零七一井", "80071井", "80071"),
        ("sudr杠184ax井", "SUDR-184AX井", "SUDR-184AX"),
    ):
        result = engine.correct_result(f"查一下{source}的井深")
        assert result.text == f"查一下{expected}的井深"
        (record,) = engine.well_records(result)
        assert record["well_name"] == well

    question = "乎中医的记录"
    assert engine.correct_with_candidates(question) == (question, (("乎中医", "呼中1"),))
    question = "太一的设计施工进度数据是什么？"
    assert engine.correct_with_candidates(question) == (question, ())
    for source in ("卤探一", "卤探1"):
        question = f"{source}的井深"
        assert engine.correct_with_candidates(question) == (question, ((source, "鲁探1"),))
    question = "鹿探一的井深"
    text, candidates = engine.correct_with_candidates(question)
    assert text == question
    assert set(candidates) == {("鹿探一", "路探1"), ("鹿探一", "麓探1")}

    for question in (
        "441（井）的井深",
        "呼中11井的井深",
        "呼中1A井的井深",
        "呼中１二井的井深",
        "呼中1-2井的井深",
        "呼中1 杠 二",
        "萨303-2103H的井深",
        "kk杠3681井的井深",
        "NB1090杠幺二井的井深",
        "NB1090杠1.2井的井深",
        "查一下XNB1090杠幺井的井深",
        "九八七一一二杠一井的井深",
    ):
        result = engine.correct_result(question)
        assert result.text == question
        assert not result.entities
        assert engine.correct_with_candidates(question) == (question, ())
    for question, well in (
        ("呼中1一共打了多少", "呼中1"),
        ("呼中1二次压裂", "呼中1"),
        ("萨303-2101H的井深", "萨303-2101H"),
        ("112_1的井深", "112_1"),
    ):
        result = engine.correct_result(question)
        assert result.text == question
        assert [match.entity for match in result.entities] == [well]

    question = "NB1090-1 112_1的井深"
    result = engine.correct_result(question)
    assert result.text == question
    assert [match.entity for match in result.entities] == ["NB1090-1", "112_1"]


def test_well_separator_omissions_require_a_unique_registration(corrector_for_names):
    engine = corrector_for_names(
        (
            "KK-368",
            "NB1090-1",
            "EBST-6-6H",
            "SUDR-220D.HH",
            "SUDR114EQ",
            "SUDR-114EQ",
            "跃114斜",
            "跃11-4斜",
            "南浅Ⅲ3-02上",
            "南浅Ⅲ30-2上",
            "乌Ⅰ1-13斜",
            "七Ⅱ3-12",
            "南Ⅲ1-4",
            "玛63X",
            "夏204x",
            "LXD-25-C01X",
            "南浅Ⅳ2-09向",
            "112_1",
        ),
    )

    for name, well in (
        ("kk三六八", "KK-368"),
        ("kk368", "KK-368"),
        ("kk杠三六八", "KK-368"),
        ("NB幺零九零幺", "NB1090-1"),
        ("EBST6杠6H", "EBST-6-6H"),
        ("EBST杠66H", "EBST-6-6H"),
        ("EBST66H", "EBST-6-6H"),
        ("SUDR杠二二零D点HH", "SUDR-220D.HH"),
        ("sudr220d点hh", "SUDR-220D.HH"),
        ("sudr杠114eq", "SUDR-114EQ"),
        ("跃11杠4斜", "跃11-4斜"),
        ("乌幺一杠一三斜", "乌Ⅰ1-13斜"),
        ("七两三杠一二", "七Ⅱ3-12"),
        ("南三一杠四", "南Ⅲ1-4"),
        ("玛六三叉", "玛63X"),
        ("夏204叉", "夏204x"),
        ("L叉D-25-C01X", "LXD-25-C01X"),
        ("南三1-4", "南Ⅲ1-4"),
        ("南浅四二杠零九向", "南浅Ⅳ2-09向"),
        ("南浅Ⅲ3杠02上", "南浅Ⅲ3-02上"),
        ("南浅Ⅲ30杠2上", "南浅Ⅲ30-2上"),
        ("一一二一", "112_1"),
    ):
        question = f"查一下{name}井的井深"
        result = engine.correct_result(question)
        assert result.text == f"查一下{well}井的井深"
        (match,) = result.entities
        assert match.entity == well
        assert match.source == question[match.start : match.end] == name

    for name, wells in (
        ("sudr114eq", {"SUDR114EQ", "SUDR-114EQ"}),
        ("跃一一四斜", {"跃114斜", "跃11-4斜"}),
        ("南浅Ⅲ302上", {"南浅Ⅲ3-02上", "南浅Ⅲ30-2上"}),
    ):
        question = f"查一下{name}井的井深"
        corrected, candidates = engine.correct_with_candidates(question)
        assert corrected == question
        assert set(candidates) == {(name, well) for well in wells}

    for question in (
        "井深1121米",
        "井深1121.5米",
        "当前密度一点二三克每立方厘米",
        "KK杠368点5米",
        "SUDR220D点HHA井",
        "查一下南III1-4井的井深",
        "查一下南一一一杠四井的井深",
        "查一下玛63叉A井的井深",
        "交叉作业需要注意什么",
        "kk3681井",
        "Xkk368井",
        "kk三六八A井",
    ):
        result = engine.correct_result(question)
        assert result.text == question
        assert result.entities == ()


def test_numbered_well_prefix_matches_all_tones_of_the_same_syllable(corrector_for_names):
    engine = corrector_for_names(("葡5-12", "朝52-138", "吉1-1", "北1-311-P54"))
    for name, well in (
        ("普5-12", "葡5-12"),
        ("普 5 - 12", "葡5-12"),
        ("找52-138", "朝52-138"),
        ("被1-311-P54", "北1-311-P54"),
    ):
        question = f"{name}的施工进度"
        assert engine.correct_with_candidates(question) == (f"{well}的施工进度", ())
        (match,) = engine.correct_result(question).entities
        assert match.source == question[match.start : match.end] == name

    for question in (
        "普5-13的施工进度",
        "普5-120的施工进度",
        "被1311H54的施工进度",
        "被1311P55的施工进度",
        "压力是5-12兆帕",
    ):
        assert engine.correct_with_candidates(question) == (question, ())

    question = "给1-1的施工进度"
    assert engine.correct_with_candidates(question) == (question, (("给1-1", "吉1-1"),))

    engine = corrector_for_names(
        ("葡5-12", "谱5-12", "方14-1", "芳14-1", "141", "北1-311-P54", "备1-311-P54")
    )
    for name, wells in (
        ("普5-12", {"葡5-12", "谱5-12"}),
        ("仿14-1", {"方14-1", "芳14-1"}),
        ("被1-311-P54", {"北1-311-P54", "备1-311-P54"}),
    ):
        question = f"{name}的井身结构"
        text, candidates = engine.correct_with_candidates(question)
        assert text == question
        assert set(candidates) == {(name, well) for well in wells}
        assert not engine.correct_result(question).entities
    (match,) = engine.correct_result("141的井身结构").entities
    assert match.entity == "141"


def test_spoken_separator_collision_keeps_all_registered_wells(corrector_for_names):
    engine = corrector_for_names(("北11", "北1-1", "环庆112", "环庆1-12", "11"))
    for name, wells in (
        ("北11", {"北11", "北1-1"}),
        ("北 11", {"北11", "北1-1"}),
        ("环庆112", {"环庆112", "环庆1-12"}),
        ("环庆一一二", {"环庆112", "环庆1-12"}),
    ):
        for suffix in ("", "。", "的施工进度", "的使用进度"):
            question = f"{name}{suffix}"
            text, candidates = engine.correct_with_candidates(question)
            assert text == question
            assert set(candidates) == {(name, well) for well in wells}
            assert not engine.correct_result(question).entities
    for source, well in (
        ("北1-1", "北1-1"),
        ("北一杠一", "北1-1"),
        ("环庆1-12", "环庆1-12"),
    ):
        question = f"{source}的施工进度"
        assert engine.correct_with_candidates(question) == (f"{well}的施工进度", ())
    for question in ("北111的施工进度", "北 11 1的施工进度", "环庆1123的施工进度"):
        assert engine.correct_with_candidates(question) == (question, ())
        assert not engine.correct_result(question).entities


def test_unique_omission_preserves_the_requested_field(corrector_for_names):
    engine = corrector_for_names(("喇5-35", "环庆1-12", "环庆112", "北+1-1", "北1-1"))
    for source, well in (
        ("喇535", "喇5-35"),
        ("喇五三五", "喇5-35"),
        ("北加号一杠一", "北+1-1"),
        ("北一杠一", "北1-1"),
    ):
        question = f"{source}的使用进度"
        assert engine.correct_with_candidates(question) == (f"{well}的使用进度", ())


def test_spoken_hash_preserves_the_registered_number(corrector_for_names):
    engine = corrector_for_names(("AB#01", "AB#1", "AB-01", "AB01#02"))
    for source, name in (
        ("AB#01", "AB#01"),
        ("AB井号零一", "AB#01"),
        ("A B 井号 零 1", "AB#01"),
        ("AB零一井 号零二", "AB01#02"),
        ("AB#1", "AB#1"),
        ("AB井号一", "AB#1"),
    ):
        question = f"{source}的施工进度"
        assert engine.correct_with_candidates(question) == (f"{name}的施工进度", ())
        (match,) = engine.correct_result(question).entities
        assert match.source == question[match.start : match.end] == source

    for question in (
        "AB井零一的施工进度",
        "AB井号临沂的施工进度",
        "AB井号零一二的施工进度",
        "AB井号零一 2的施工进度",
    ):
        assert engine.correct_with_candidates(question) == (question, ())
        assert not engine.correct_result(question).entities


def test_arabic_digit_can_represent_a_well_prefix_numeral(corrector_for_names):
    engine = corrector_for_names(("七里29",))
    name = "7 里 29"
    question = f"{name}的设计井深"
    assert engine.correct_with_candidates(question) == ("七里29的设计井深", ())
    (match,) = engine.correct_result(question).entities
    assert match.source == question[match.start : match.end] == name

    for question in ("7里28的设计井深", "距离为7里29米"):
        assert engine.correct_with_candidates(question) == (question, ())

    engine = corrector_for_names(("七里29", "七里2-9"))
    question = f"{name}的设计井深"
    assert engine.correct_with_candidates(question) == ("七里29的设计井深", ())


def test_web_well_questions_use_complete_registry_identities(corrector_for_names):
    engine = corrector_for_names(("112_3", "8177-1", "南Ⅲ3-06-1向", "南浅Ⅱ1-6下向", "博孜5"))
    for source, name in (
        ("1123", "112_3"),
        ("81771", "8177-1"),
        ("南33061项", "南Ⅲ3-06-1向"),
        ("南浅216下巷", "南浅Ⅱ1-6下向"),
        ("柏资5", "博孜5"),
        ("柏资舞", "博孜5"),
        ("南 33061 项", "南Ⅲ3-06-1向"),
        ("南浅　216 下巷", "南浅Ⅱ1-6下向"),
        ("柏资 5", "博孜5"),
    ):
        question = f"查询一下{source}的设计剖面。"
        result = engine.correct_result(question)
        assert result.text == question.replace(source, name)
        (match,) = result.entities
        assert (match.entity, question[match.start : match.end]) == (
            name,
            source,
        )
    for source, name in (
        ("南3306以像", "南Ⅲ3-06-1向"),
        ("南寝216下乡", "南浅Ⅱ1-6下向"),
        ("博字舞", "博孜5"),
        ("脖子", ""),
    ):
        question = f"查询一下{source}的设计剖面。"
        assert engine.correct_with_candidates(question) == (question, ((source, name),))
    for question in (
        "查询一下1123米的井深",
        "井深81771米",
        "压力下降了",
        "柏树的生长环境",
        "查询1123的平方",
    ):
        assert engine.correct_with_candidates(question) == (question, ())
        assert not engine.correct_result(question).entities


def test_web_well_edits_preserve_identity_and_whole_subject(corrector_for_names):
    engine = corrector_for_names(
        (
            "AYUN-18",
            "EBSK-7-4H",
            "EBSK-7-4H-1",
            "AL-17",
            "AL-27",
            "ASL-37",
            "FL-37",
            "南浅Ⅱ1-6下向",
            "博孜5",
            "前2",
        ),
    )
    for span, question, name in (
        ("AYUNE8", "查询AYUNE8的施工进度。", "AYUN-18"),
        ("ebbsk74H1", "查询ebbsk74H1的施工进度。", "EBSK-7-4H-1"),
        ("南浅216下巷", "查询一下南浅216下巷的实际泡面。", "南浅Ⅱ1-6下向"),
        ("南浅216下乡", "查询一下南浅216下乡的设计方面。", "南浅Ⅱ1-6下向"),
        ("脖子舞", "脖子舞的设计泡面。", "博孜5"),
    ):
        assert engine.correct_with_candidates(question) == (question.replace(span, name), ())
        (match,) = engine.correct_result(question).entities
        assert (question[match.start : match.end], match.entity) == (
            span,
            name,
        )
    for source, targets in (
        ("AL37", {"AL-17", "AL-27", "ASL-37", "FL-37"}),
        ("EBSK74HE", {"EBSK-7-4H", "EBSK-7-4H-1"}),
    ):
        question = f"查询{source}的施工进度。"
        text, choices = engine.correct_with_candidates(question)
        assert text == question
        assert set(choices) == {(source, name) for name in targets}
        assert not engine.correct_result(question).entities
    for question, span, target in (
        ("查询一下南前二由下项的设计剖面。", "南前二由下项", ""),
        ("查询一下南检216下象的设计剖面。", "南检216下象", "南浅Ⅱ1-6下向"),
        ("查询一下南浅216下项目的设计方面。", "南浅216下项目", "南浅Ⅱ1-6下向"),
        ("查询AHL37。", "AHL37", "ASL-37"),
        ("查询Au218的施工进度。", "Au218", ""),
        ("查询不自古的施工进度。", "不自古", ""),
        ("对啊，他们现在博子股的设计方面不应该就可以求这个吗？", "博子股", ""),
    ):
        assert engine.correct_with_candidates(question) == (question, ((span, target),))
        assert not engine.correct_result(question).entities
    for question in (
        "脖子疼",
        "这个脖子舞怎么跳",
        "查询CO2的密度",
        "查询H2S的井下浓度",
        "请查询30m的井深",
        "查询X/AL37的施工进度",
        "钻头的设计寿命是多少",
        "脖子舞的设计风格",
        "脖子舞的设计寿命",
        "脖子舞的设计封面",
        "设备的施工方案",
        "合同AL37的施工进度",
        "总和AL37的设计剖面",
        "会同AL37的设计剖面",
        "合同1123的设计剖面",
        "查询AL37的价格",
    ):
        assert engine.correct_with_candidates(question) == (question, ())


def test_code_edits_preserve_competing_registered_names_before_rewriting(tmp_path):
    terms = tmp_path / "terms.txt"
    terms.write_text("井深\n")
    wells = tmp_path / "well_names.txt"
    wells.write_text("aKL-072\nAKL_072\nAL-073\nABB-49\n")
    engine = SpeechCorrector(terms, wells)
    for source, target in (("AL-072", "aKL-072"), ("Abbb49", "ABB-49"), ("abb49", "ABB-49")):
        question = f"查询{source}的井深"
        text, choices = engine.correct_with_candidates(question)
        if source == "AL-072":
            assert text == question
            assert set(choices) == {(source, target), (source, "AL-073")}
        else:
            assert (text, choices) == (question.replace(source, target), ())
    assert engine.correct_with_candidates("查询AL_072的井深") == ("查询AKL_072的井深", ())
    assert engine.correct_with_candidates("查询Abbb49与AL-073的井深") == (
        "查询ABB-49与AL-073的井深",
        (),
    )


def test_spoken_well_separators_distinguish_hyphen_and_underscore(tmp_path):
    pytest.importorskip("asr_corrector")
    terms = tmp_path / "terms.txt"
    terms.write_text("井深\n", encoding="utf-8")
    wells = tmp_path / "well_names.txt"
    wells.write_text(
        "NB1090-1\nNB1090_1\n",
        encoding="utf-8",
    )
    engine = SpeechCorrector(terms, wells)

    for spoken, separator in (("杠", "-"), ("下划线", "_")):
        question = f"NB幺零九零{spoken}幺井昨天的井深是多少？"
        expected = f"NB1090{separator}1井昨天的井深是多少？"
        assert engine.correct_with_candidates(question) == (expected, ())

    for separator in ("-", "_"):
        question = f"NB一零九零{separator}一井二〇二六年五月两日报的压力是一〇两兆帕。"
        expected = f"NB1090{separator}1井二〇二六年五月两日报的压力是一〇两兆帕。"
        assert engine.correct_with_candidates(question) == (expected, ())


def test_registered_names_distinguish_roman_digits_and_quantities(tmp_path):
    pytest.importorskip("asr_corrector")
    terms = tmp_path / "terms.txt"
    terms.write_text("井深\n压力\n", encoding="utf-8")
    wells = tmp_path / "well_names.txt"
    wells.write_text("乌12-15\n乌Ⅰ2-15\n力1\n方112\n间14\n", encoding="utf-8")
    engine = SpeechCorrector(terms, wells)

    for name in ("乌12-15", "乌Ⅰ2-15", "力1", "方112", "间14"):
        result = engine.correct_result(f"查一下{name}井的井深")
        assert [match.entity for match in result.entities] == [name]
    for sentence in ("压力1兆帕", "体积为立方112米", "时间14分钟"):
        result = engine.correct_result(sentence)
        assert result.text == sentence
        assert not result.entities


@pytest.mark.skipif(sys.version_info[:2] != (3, 12), reason="asr-corrector requires Python 3.12")
def test_near_well_suffix_preserves_registered_terms_and_ambiguous_wells(corrector_for_names):
    engine = corrector_for_names(("曙探1", "天湾102", "呼中1", "路探1", "麓探1"))

    for source, expected in (
        ("鼠探衣锦的井身结构是什么样", "曙探1井的井身结构是什么样"),
        ("鼠探衣锦和天弯一零二锦的井深各是多少", "曙探1井和天湾102井的井深各是多少"),
        ("呼中1紧挨着哪口井", "呼中1紧挨着哪口井"),
        ("天湾102仅钻了多少米", "天湾102仅钻了多少米"),
    ):
        assert engine.correct_with_candidates(source) == (expected, ())

    for source in ("鼠探衣静液柱压力是多少", "鼠探衣进尺是多少", "鼠探衣锦旗的图案"):
        assert engine.correct_with_candidates(source) == (source, (("鼠探衣", "曙探1"),))

    source = "鹿探一锦的井深"
    text, candidates = engine.correct_with_candidates(source)
    assert text == source
    assert set(candidates) == {("鹿探一", "路探1"), ("鹿探一", "麓探1")}


def test_mqtt_well_is_scoped_to_one_turn_and_competes_with_registered_wells(tmp_path):
    terms = tmp_path / "terms.txt"
    terms.write_text("井深\n")
    wells = tmp_path / "well_names.txt"
    wells.write_text("AYUN-18\n嘉探3\n")
    engine = SpeechCorrector(terms, wells)
    q = "查询AXUNE8的井深"
    current = "aXUN-18"
    assert engine.correct_with_candidates(q, current_well=current) == ("查询aXUN-18的井深", ())
    assert engine.correct_with_candidates("查询axun杠一八的井深", current_well=current) == (
        "查询aXUN-18的井深",
        (),
    )
    assert engine.correct_with_candidates(q, current_well="新探27")[0] == q
    assert engine.correct_with_candidates(q)[0] == q
    assert engine.correct_with_candidates("查询AYUN18的井深", current_well=current) == (
        "查询AYUN-18的井深",
        (),
    )
    assert engine.correct_with_candidates("查询新炭二七的井深", current_well="新探27") == (
        "查询新探27的井深",
        (),
    )
    q = "查询佳探三的井深"
    text, choices = engine.correct_with_candidates(q, current_well="家探3")
    assert text == q and set(choices) == {("佳探三", "嘉探3"), ("佳探三", "家探3")}
    assert engine.correct_with_candidates("查询嘉探3的井深", current_well="家探3") == (
        "查询嘉探3的井深",
        (),
    )
