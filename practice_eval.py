"""跟练打分：判断一次练习动作是否达到目标词。

只做确定性判断（模型输出 + 序列统计），不做逐关节纠正，也不宣称
"手语标准度"。模型判的是"与目标词的一致度"，这一步的结论只用于反馈
与记录，不改变复习排程。
"""

from __future__ import annotations

from typing import Any

import re

import numpy as np

from sign_baseline import predict_sequence, validate_sequence

# 判定阈值。改这里就能调整严格程度，不需要动接口。
MIN_VALID_FRAMES = 30          # 有效手部帧下限（与拒识门槛一致）
FRAME_COUNT = 60                 # 与前端采集帧数一致
STABLE_VALID_RATIO = 0.55      # 有效帧占总帧数，低于此值说明手没稳定在画面里
MOTION_LOW = 0.008             # 平均帧间位移下限，低于此值判为动作幅度太小
MOTION_HIGH = 0.350            # 平均帧间位移上限，高于此值判为动作过快
ACTIVE_FRAME_MIN = 12          # 有明显运动的帧数下限
STABLE_MARGIN = 0.15           # 置信度足够时仍要求 top2 差距，避免"差不多像"
WEAK_CONFIDENCE = 0.50         # 低于此值视为模型没把握，不说"像某个词"

HINTS = {
    "no_hand": "手没有完整进到画面里，往中间坐一点再试一次。",
    "low_motion": "动作幅度有点小，手臂再打开一些。",
    "too_fast": "做得太快了，跟着示范慢一点。",
    "low_confidence": "动作对上了「{target}」，但这次把握只有 {pct}%（要 {need}% 以上才算对）。放慢一点、手抬稳一点，再做一遍。",
    "ambiguous": "动作接近「{target}」了，但和另一个词的区分度不够（差 {margin:.2f}，要 {need:.2f} 以上）。动作再清楚一点。",
    "hand_missing": "画面里有 {missing} 帧没检测到手（有效 {valid}/60），多半是做的时候手出了画框或者人没坐正。整个人进画面、手放低一点，再来一次。",
    "different": "这次做出的动作更像「{predicted}」，你要做的是「{target}」，看下示范再试。",
    "uncertain": "这次没有看清，手放回起始位置，完整做一遍。",
    "passed": "做对了，和「{target}」的动作一致。",
}


def _frame_stats(array: np.ndarray) -> dict[str, Any]:
    """从 60x126 的序列里算出有效帧、运动幅度、活跃帧数。"""
    left_on = np.max(np.abs(array[:, :63]), axis=1) > 1e-8
    right_on = np.max(np.abs(array[:, 63:]), axis=1) > 1e-8
    present = left_on | right_on
    valid_frames = int(present.sum())

    # 每一帧取双手 21 个点的 (x, y)，位移按相邻有效帧计算；
    # 只统计这一帧里真的出现的那只手，否则另一只手的静止点会把幅度摊薄一半。
    points = array[:, :126].reshape(len(array), 2, 21, 3)[:, :, :, :2]
    hands_on = np.stack([left_on, right_on], axis=1)
    steps = []
    for index in range(1, len(array)):
        if not (present[index] and present[index - 1]):
            continue
        delta = points[index] - points[index - 1]
        per_point = np.linalg.norm(delta, axis=-1)          # (2, 21)
        used = hands_on[index] | hands_on[index - 1]
        if not used.any():
            continue
        steps.append(float(per_point[used].mean()))
    motion = float(np.mean(steps)) if steps else 0.0
    active_frames = int(sum(1 for value in steps if value > MOTION_LOW))
    return {
        "validFrames": valid_frames,
        "validRatio": round(valid_frames / float(len(array)), 3),
        "motion": round(motion, 4),
        "activeFrames": active_frames,
    }


def evaluate_practice(target: str, sequence: Any, bundle: dict[str, Any], *, threshold: float,
                      margin_threshold: float, min_selected_frames: int, demo: dict[str, Any] | None = None) -> dict[str, Any]:
    """返回一次练习的判定结果，字段直接给前端和 Agent 使用。"""
    array = validate_sequence(sequence)          # 形状不对会抛 ValueError
    stats = _frame_stats(array)
    target_word = str(target or "").split(" ")[0]
    target_word = re.sub(r"[（(].*$", "", target_word).strip() or str(target or "")
    base = {
        "target": target,
        "predicted": None,
        "confidence": 0.0,
        "margin": 0.0,
        "passed": False,
        "reason": "uncertain",
        "hint": HINTS["uncertain"],
        "demo": demo or {},
        **stats,
    }

    # 判定只用识别接口那一套标准：同一个模型、同一个阈值、同一个有效帧门槛。
    # 跟练不额外发明"幅度""稳定度"之类的第二套规则，避免同一个动作两边结论不同。
    if stats["validFrames"] == 0:
        base["reason"] = "no_hand"
        base["hint"] = HINTS["no_hand"]
        return base

    prediction = predict_sequence(sequence, bundle, threshold=threshold,
                                  margin_threshold=margin_threshold,
                                  min_selected_frames=min_selected_frames)
    accepted = bool(prediction.get("accepted"))
    label = prediction.get("label")
    candidate = prediction.get("candidate_label")
    confidence = float(prediction.get("confidence") or 0.0)
    margin = float(prediction.get("top2_margin") or 0.0)
    shown = label if accepted else candidate
    base.update({"predicted": shown, "confidence": round(confidence, 4), "margin": round(margin, 4),
                 "accepted": accepted})

    if accepted and label == target_word:
        base["passed"] = True
        base["reason"] = "passed"
        base["hint"] = HINTS["passed"].format(target=target_word)
        return base
    if accepted and label and label != target_word:
        base["reason"] = "different"
        base["hint"] = HINTS["different"].format(predicted=label, target=target_word)
        return base
    if not candidate or confidence < WEAK_CONFIDENCE:
        base["reason"] = "uncertain"
        base["hint"] = HINTS["uncertain"]
        return base
    if candidate == target_word:
        base["reason"] = "low_confidence"
        base["hint"] = HINTS["low_confidence"].format(
            target=target_word, pct=round(confidence * 100), need=round(threshold * 100))
        return base
    base["reason"] = "different"
    base["hint"] = HINTS["different"].format(predicted=candidate, target=target_word)
    return base

    base["reason"] = "uncertain"
    base["hint"] = HINTS["uncertain"]
    return base
