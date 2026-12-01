"""English labels for source headers used in the archived configuration tables."""
from hashlib import sha256

ALIASES = {
    "\u4e1c\u597d\u6c27\u6c602-\u603b\u78f7(mg/L)": "east_aerobic2_tp",
    "\u4e1c\u7f3a\u6c27\u6c60-\u603b\u6c2e(mg/L)": "east_anoxic_tn",
    "\u4e8c\u671f\u51fa\u6c34\u6d41\u91cf": "phase_ii_effluent_flow",
    "\u51fa\u6c34PH": "effluent_ph",
    "\u51fa\u6c34SCOD": "effluent_scod",
    "\u51fa\u6c34\u603b\u6c2e(mg/l)": "effluent_tn",
    "\u51fa\u6c34\u6d41\u91cf(m3/h)": "effluent_flow",
    "\u603b\u51fa\u6c34\u6d41\u91cf": "total_effluent_flow",
    "\u603b\u6c2e": "effluent_tn",
    "\u603b\u6c2ein": "influent_tn",
    "\u603b\u78f7in": "influent_tp",
    "\u6c14\u6e29(\u2103)": "air_temperature",
    "\u6c28\u6c2e": "effluent_ammonia",
    "\u6c28\u6c2ein": "influent_ammonia",
    "\u751f\u5316\u6c60\u8fdb\u6c34-COD(mg/L)": "biological_inlet_cod",
    "\u751f\u5316\u6c60\u8fdb\u6c34-\u603b\u6c2e(mg/L)": "biological_inlet_tn",
    "\u751f\u5316\u6c60\u8fdb\u6c34-\u603b\u78f7(mg/L)": "biological_inlet_tp",
    "\u751f\u5316\u6c60\u8fdb\u6c34-\u6c28\u6c2e(mg/L)": "biological_inlet_ammonia",
    "\u897f\u597d\u6c27\u6c602-\u603b\u78f7(mg/L)": "west_aerobic2_tp",
    "\u897f\u7f3a\u6c27\u6c60-\u603b\u6c2e(mg/L)": "west_anoxic_tn",
}

def public_feature(feature):
    head, sep, tail = feature.partition("__")
    label = ALIASES.get(head, head)
    if not label.isascii():
        label = "channel_" + sha256(head.encode("utf-8")).hexdigest()[:12]
    return label + sep + tail

def source_feature(feature, plant):
    head, sep, tail = feature.partition("__")
    aliases = {value: key for key, value in ALIASES.items()}
    if plant == "A":
        aliases["effluent_tn"] = "\u51fa\u6c34\u603b\u6c2e(mg/l)"
    return aliases.get(head, head) + sep + tail
