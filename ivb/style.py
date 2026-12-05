"""Darstellung der Levels: Label, Farbe, Linienstil, Breite."""

# Level-Stil: Schlüssel -> (Label, Farbe, Linienstil, Breite)
LEVEL_STYLE = {
    "ivb_high": ("IVB HIGH", "#F2B705", "solid", 2),
    "ivb_mid": ("IVB MID", "#B8A06A", "solid", 1),
    "ivb_low": ("IVB LOW", "#F2B705", "solid", 2),
    "prot_up": ("PROT UP", "#FF3D8B", "dash", 1.5),
    "prot_dn": ("PROT DN", "#FF3D8B", "dash", 1.5),
    "ext_avg_up": ("EXT AVG UP", "#FF6FA8", "dash", 1.5),
    "ext_avg_dn": ("EXT AVG DN", "#FF6FA8", "dash", 1.5),
    "std1_up": ("STD-1 UP", "#E58FB4", "dash", 1),
    "std1_dn": ("STD-1 DN", "#E58FB4", "dash", 1),
    "std2_up": ("STD-2 UP", "#C79AB2", "dash", 1),
    "std2_dn": ("STD-2 DN", "#C79AB2", "dash", 1),
    "std3_up": ("STD-3 UP", "#A895A6", "dash", 1),
    "std3_dn": ("STD-3 DN", "#A895A6", "dash", 1),
    "pd_ivb_high": ("PD IVB HIGH", "#C9971A", "dot", 1.2),
    "pd_ivb_mid": ("PD IVB MID", "#9C8858", "dot", 1.2),
    "pd_ivb_low": ("PD IVB LOW", "#C9971A", "dot", 1.2),
}
