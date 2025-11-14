
CLINICAL_GROUPS = {


    "demographic_usage": [
        "age_original",
        "ed_visit_count",
        "ho_ambulance_count",
        "total_duration",
    ],


    "acute_events": [
        "is_urg_readm",
        "is_ambulance",
        "is_icu_start_ho",

        "adm_renal_failure",
        "adm_respiratory_failure",
        "adm_sepsis",
        "adm_shock",
        "adm_pneumonia",
        "adm_chest_pain",
        "adm_mi",
        "adm_trauma",
    ],

    "chronic_comorbidities": [
        "dx_chf", "dx_chf_adm",
        "dx_cns_cancer",
        "dx_heme_cancer_1", "dx_heme_cancer_2", "dx_heme_cancer_3",
        "dx_metastatic_solid_cancer",
        "dx_renal_1", "dx_renal_2",
        "dx_dementia", "dx_frailty",

        "dx_acute_resp_failure",
        "dx_endo_1",
    ],

  
    "cancers": [
        "dx_lung_cancer",
        "dx_gi_cancer_1", "dx_gi_cancer_2", "dx_gi_cancer_3",
        "dx_gu_cancer_1",
        "dx_chest_cancer_1",
        "dx_breast_cancer",

        "adm_lung_cancer",
        "adm_brain_cancer",
        "adm_orl_cancer",
    ],

  
    "risk_flags": [
        "dx_anticoagulation",
        "dx_past_pe",
        "dx_recent_pe",
        "dx_recent_gi_bleed",
    ],

    "service_categories": [
        "gender",
        "living_status",
        "admission_group",
        "service_group",
        "flu_season",
        "CSO",
        "oym",
    ],
}
