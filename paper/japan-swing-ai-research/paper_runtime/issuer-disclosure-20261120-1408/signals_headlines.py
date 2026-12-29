"""Test the contrast between a weak year-over-year headline and a beat of known guidance."""


def select(frame, _actions):
    f = frame.loc[frame.on_last_stamp & frame.window_unverified.eq(0) & ~frame.contaminated].copy()
    annual = f.kind.eq("report") & f.CurPerType.eq("FY") & f.initial & f.adjacent_next
    surprise = f.OP / f.old_op.where(f.old_op.gt(0)) - 1
    qualifies = (annual & surprise.ge(.10) & f.prev_OP.gt(0) & f.OP.le(.90 * f.prev_OP)
                 & f.NxFOP.gt(f.OP))
    columns = ["entry", "code", "DiscNo", "stamp", "DocType", "CurFYSt", "CurFYEn",
               "CurPerType", "prev_doc", "old_op_doc", "prev_OP", "OP", "old_op", "NxFOP"]
    return {"IDR30": f.loc[qualifies, columns].assign(score=surprise[qualifies])}
